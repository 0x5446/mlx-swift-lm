// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Speculative decoding from a caller-supplied prediction ("predicted outputs").
///
/// Each round proposes the next chunk of `prediction`, verifies it in one forward pass, keeps the
/// longest matching prefix plus one verifier token, and rewinds rejected cache positions. When the
/// output leaves the prediction, drafts re-align on the last generated tokens, then fall back to
/// prompt lookup, then to plain decoding. No draft model is used. Exact only with greedy sampling.
public struct PredictedOutputTokenIterator: TokenIteratorProtocol {

    var y: LMInput.Text
    let model: any LanguageModel

    public internal(set) var state: LMOutput.State?
    let cacheStorage: KVCacheStorage
    var cache: [KVCache] {
        get { cacheStorage.cache }
        set { cacheStorage.replace(with: newValue) }
    }
    var kvCachePlan: KVCachePlan { cacheStorage.plan }

    var processor: LogitProcessor?
    let sampler: LogitSampler

    public var tokenCount: Int { telemetry.emittedTokenCount }
    public let maxTokens: Int?

    /// Most tokens proposed per verification pass.
    let maxDraftTokens: Int
    /// Tokens proposed in the first pass and after a rejection; doubles after a fully accepted pass.
    let baseDraftTokens: Int
    private var draftWindow: Int
    /// Length of the suffix of generated tokens used to re-align with the prediction or prompt.
    let matchLength: Int

    let prediction: [Int]
    let promptTokens: [Int]
    /// Position in `prediction` of the token expected next, or `nil` while unaligned.
    private var predictionCursor: Int? = 0
    /// Prompt-lookup continuation currently being proposed: position in `promptTokens`.
    private var promptCursor: Int?
    /// Every token emitted so far (accepted drafts and verifier tokens), for re-alignment.
    private var generated = [Int]()

    private var pendingTokens = [Int]()
    private var pendingIndex = 0
    /// Pending tokens already written to the cache (the final verifier token of a round is not).
    private var committedPendingTokenCount = 0

    public var promptPrefillTime: TimeInterval = 0.0
    private var telemetry = SpeculativeDecodingTelemetry()
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        telemetry.roundCount > 0 ? telemetry : nil
    }

    /// Why speculation stopped for the rest of the stream, or `nil` while it is active.
    private(set) var passthroughReason: String?

    public mutating func recordEmittedToken(_ token: Int) {
        processor?.didEmit(token: token)
    }

    public mutating func discardGeneratedToken() {
        telemetry.discardGeneratedToken()
    }

    /// - Parameters:
    ///   - input: language model input (the full prompt; a prefix already in `cache` is skipped
    ///     by the model's `prepare`)
    ///   - model: the target model
    ///   - cache: optional KV cache, e.g. one kept across regenerations of the same prompt prefix
    ///   - prediction: token IDs the caller expects the output to contain, in order
    ///   - parameters: generation parameters; speculation is exact only with greedy sampling
    ///   - maxDraftTokens: most tokens proposed per verification pass
    ///   - baseDraftTokens: first and post-rejection pass size; grows ×2 up to `maxDraftTokens`
    ///     while passes are fully accepted (defaults to `maxDraftTokens`)
    ///   - matchLength: suffix length used to re-align with the prediction or the prompt
    ///   - lookupContext: tokens searched by prompt lookup; defaults to `input`
    public init(
        input: LMInput,
        model: any LanguageModel,
        cache: [KVCache]? = nil,
        state: LMOutput.State? = nil,
        prediction: [Int],
        parameters: GenerateParameters,
        maxDraftTokens: Int = 8,
        baseDraftTokens: Int? = nil,
        matchLength: Int = 3,
        lookupContext: [Int]? = nil,
        components: GenerationComponents = .init()
    ) throws {
        precondition(maxDraftTokens > 0, "maxDraftTokens must be positive")
        precondition(matchLength > 0, "matchLength must be positive")
        guard !model.capabilities.contains(.blockDiffusion) else {
            throw GenerateError.unsupportedSpeculativeDecoding(String(describing: type(of: model)))
        }
        let plan = try parameters.kvCachePlan()
        let storage = try plan.validated(
            KVCacheStorage(cache ?? (try model.newCache(parameters: parameters)), plan: plan))
        if !canTrimPromptCache(storage.cache) {
            guard let probe = storage.beginRound(maximumPositions: maxDraftTokens + 1) else {
                throw KVCacheError(
                    message: "Predicted outputs require a trimmable or stageable KV cache.")
            }
            storage.rollback(probe)
        }

        self.y = input.text
        self.model = model
        self.cacheStorage = storage
        self.state = state
        self.sampler = parameters.sampler()
        try components.validate(parameters: parameters)
        self.processor = components.logitProcessor(parameters: parameters, model: model)
        self.maxTokens = parameters.maxTokens
        self.maxDraftTokens = maxDraftTokens
        self.baseDraftTokens = Swift.min(baseDraftTokens ?? maxDraftTokens, maxDraftTokens)
        self.draftWindow = self.baseDraftTokens
        self.matchLength = matchLength
        self.prediction = prediction
        // The full prompt for prompt lookup; `input` may hold only the uncached tail.
        self.promptTokens = lookupContext ?? input.text.tokens.asArray(Int.self)
        if prediction.isEmpty { predictionCursor = nil }

        self.promptPrefillTime = try measure {
            try prepare(input: input, prefill: parameters.prefill)
        }
    }

    mutating func prepare(input: LMInput, prefill: PrefillParameters = .init()) throws {
        processor?.prompt(input.text.tokens)
        prefill.prefix?(cacheStorage.processedTokenCount)
        let inputLength = input.text.cacheSequenceLength
        switch try model.prepare(input, cache: cache, state: state, prefill: prefill) {
        case .tokens(let tokens):
            let remaining = tokens.cacheSequenceLength
            precondition(remaining <= inputLength, "prepare returned more tokens than it received")
            cacheStorage.commitProcessedTokens(inputLength - remaining)
            y = tokens
            let total = input.text.tokens.size
            prefill.progress?(total, total)
        case .logits(let result):
            cacheStorage.commitProcessedTokens(inputLength)
            var logits = result.logits[0..., -1, 0...]
            logits = processor?.process(logits: logits) ?? logits
            let token = sampler.sample(logits: logits)
            processor?.didSample(token: token)
            y = .init(tokens: token)
            state = result.state
            pendingTokens.append(token.item(Int.self))
            noteGenerated([pendingTokens[0]])
        }
        try kvCachePlan.applyAndValidate(to: cacheStorage)
    }

    // MARK: - Draft source

    /// Next tokens to propose, at most `limit`.
    private mutating func proposal(limit: Int) -> [Int] {
        if let p = predictionCursor, p < prediction.count {
            return Array(prediction[p ..< Swift.min(prediction.count, p + limit)])
        }
        if let q = promptCursor, q < promptTokens.count {
            return Array(promptTokens[q ..< Swift.min(promptTokens.count, q + limit)])
        }
        return []
    }

    /// Records emitted tokens and advances or re-aligns the draft cursors.
    private mutating func noteGenerated(_ tokens: [Int]) {
        for t in tokens {
            generated.append(t)
            if let p = predictionCursor {
                predictionCursor = (p < prediction.count && prediction[p] == t) ? p + 1 : nil
            }
            if let q = promptCursor {
                promptCursor = (q < promptTokens.count && promptTokens[q] == t) ? q + 1 : nil
            }
        }
        if predictionCursor == nil || predictionCursor! >= prediction.count {
            predictionCursor = Self.realign(generated, in: prediction, matchLength: matchLength)
        }
        if predictionCursor == nil, promptCursor == nil || promptCursor! >= promptTokens.count {
            promptCursor = Self.realign(generated, in: promptTokens, matchLength: matchLength)
        }
    }

    /// Position after the last occurrence in `source` of the final `matchLength` tokens of
    /// `history` that still has a continuation, or `nil`.
    static func realign(_ history: [Int], in source: [Int], matchLength: Int) -> Int? {
        let n = Swift.min(matchLength, history.count)
        guard n > 0, source.count > n else { return nil }
        let suffix = history[(history.count - n)...]
        var i = source.count - n - 1
        while i >= 0 {
            if source[i ..< i + n].elementsEqual(suffix) { return i + n }
            i -= 1
        }
        return nil
    }

    // MARK: - Rounds

    mutating func speculateRound() {
        let remaining = maxTokens.map { $0 - tokenCount } ?? maxDraftTokens
        guard remaining > 0 else { return }
        let draft = passthroughReason == nil ? proposal(limit: Swift.min(remaining, draftWindow)) : []
        guard !draft.isEmpty else {
            plainRound()
            return
        }
        let numDraft = draft.count
        let ySize = y.cacheSequenceLength
        let roundWidth = ySize + numDraft
        let round = cache.isEmpty ? nil : cacheStorage.beginRound(maximumPositions: roundWidth)
        if round == nil, !cache.allSatisfy({ $0.isTrimmable(after: roundWidth) }) {
            passthroughReason = "KV cache can neither stage nor trim a verification round"
            plainRound()
            return
        }

        let draftArray = MLXArray(draft.map { Int32($0) })
        let verifyInput = LMInput.Text(tokens: concatenated([y.tokens, draftArray]))
        let verifyStart = verifyInput.tokens.dim(0) - (numDraft + 1)
        let result = model(verifyInput[text: .newAxis], cache: round?.caches ?? cache, state: state)
        if round == nil {
            cacheStorage.commitProcessedTokens(verifyInput.cacheSequenceLength)
        }
        state = result.state

        let verified: [Int]
        if var verifyProcessor = processor?.copy() {
            var sampled = [Int]()
            for i in 0 ... numDraft {
                var logits = result.logits[0..., verifyStart + i, 0...]
                logits = verifyProcessor.process(logits: logits)
                let token = sampler.sample(logits: logits)
                verifyProcessor.didSample(token: token)
                sampled.append(token.item(Int.self))
            }
            verified = sampled
        } else {
            let logits = result.logits[0..., verifyStart..., 0...].squeezed(axis: 0)
            let tokens = sampler.sample(logits: logits)
            eval(tokens)
            verified = tokens.asArray(Int.self)
        }

        var accepted = 0
        while accepted < numDraft, verified[accepted] == draft[accepted] {
            processor?.didSample(token: MLXArray(Int32(draft[accepted])))
            accepted += 1
        }
        // Bigger passes cost less per token, but a rejection wastes the rest of the pass.
        draftWindow = accepted == numDraft
            ? Swift.min(maxDraftTokens, 2 * (draftWindow + 1) - 1) : baseDraftTokens
        let finalToken = verified[accepted]
        processor?.didSample(token: MLXArray(Int32(finalToken)))
        pendingTokens.append(contentsOf: draft[0 ..< accepted])
        pendingTokens.append(finalToken)
        committedPendingTokenCount = accepted
        telemetry.recordRound(
            drafted: numDraft, accepted: accepted, targetVerified: numDraft + 1, draftModelCalls: 0)

        if let round {
            cacheStorage.commit(round, retaining: ySize + accepted)
        } else {
            cacheStorage.trim(numDraft - accepted)
        }
        kvCachePlan.apply(to: cacheStorage)
        y = .init(tokens: MLXArray([Int32(finalToken)]))
        noteGenerated(Array(draft[0 ..< accepted]) + [finalToken])
    }

    private mutating func plainRound() {
        let result = model(y[text: .newAxis], cache: cache, state: state)
        cacheStorage.commitProcessedTokens(y.cacheSequenceLength)
        state = result.state
        var logits = result.logits[0..., -1, 0...]
        logits = processor?.process(logits: logits) ?? logits
        let token = sampler.sample(logits: logits)
        processor?.didSample(token: token)
        eval(token)
        let t = token.item(Int.self)
        pendingTokens.append(t)
        committedPendingTokenCount = 0
        y = .init(tokens: token)
        kvCachePlan.apply(to: cacheStorage)
        noteGenerated([t])
    }

    mutating public func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        if pendingIndex < pendingTokens.count {
            let t = pendingTokens[pendingIndex]
            pendingIndex += 1
            telemetry.recordGeneratedToken()
            return t
        }
        pendingTokens.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
        autoreleasepool { speculateRound() }
        if pendingTokens.isEmpty { return nil }
        let t = pendingTokens[pendingIndex]
        pendingIndex += 1
        telemetry.recordGeneratedToken()
        return t
    }
}

extension PredictedOutputTokenIterator: GenerationFinalizingTokenIterator {
    mutating func finalizeGeneration() {
        defer { processor?.finalizeGeneration() }
        // Accepted drafts written to the cache but not consumed by the caller are rewound, so the
        // cache ends exactly at the last returned token (it can then be reused as a prefix).
        let consumed = Swift.min(pendingIndex, committedPendingTokenCount)
        let lookahead = committedPendingTokenCount - consumed
        if lookahead > 0 {
            cacheStorage.rewindLastRound(lookahead)
        }
    }
}
