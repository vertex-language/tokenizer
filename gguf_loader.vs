/// GGUF embedded tokenizer metadata (`tokenizer.ggml.*`) loader.
package tokenizer

import { HashMap } from "collections"
import "gguf"

@derive(Clone, Debug)
public struct GgufLoadOptions {
    /// If `true`, return `Err(UnsupportedPreTokenizer)` for unrecognized `tokenizer.ggml.pre` names
    /// instead of falling back to `"default"`.
    public strictPreTokenizer: bool
}

implement GgufLoadOptions {
    public func new() -> GgufLoadOptions {
        GgufLoadOptions { strictPreTokenizer: false }
    }

    public func withStrictPreTokenizer(var self, strict: bool) -> GgufLoadOptions {
        self.strictPreTokenizer = strict
        self
    }
}

/// GGUF `tokenizer.ggml.token_type` constants.
const GGUF_TOKEN_NORMAL: int32 = 1
const GGUF_TOKEN_UNKNOWN: int32 = 2
const GGUF_TOKEN_CONTROL: int32 = 3
const GGUF_TOKEN_USER_DEFINED: int32 = 4
const GGUF_TOKEN_UNUSED: int32 = 5
const GGUF_TOKEN_BYTE: int32 = 6

internal func loadFromGgufHeader(header: &gguf.Header, opts: &GgufLoadOptions) -> Result<Tokenizer> {
    let Some(tokensArr) = header.getStringArray("tokenizer.ggml.tokens") else {
        return Err(Error.new(
            ErrorKind.InvalidFormat,
            String.from("GGUF header missing `tokenizer.ggml.tokens` array"),
        ))
    }
    if tokensArr.len() > DEFAULT_MAX_VOCAB_SIZE {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("GGUF tokenizer vocab length {} exceeds max limit", tokensArr.len()),
        ))
    }

    let modelKind = header.getString("tokenizer.ggml.model").unwrapOr("gpt2")
    let preName = header.getString("tokenizer.ggml.pre").unwrapOr("default")

    var vocab: HashMap<string, uint32> = HashMap.withCapacity(tokensArr.len())
    var idToToken: Vec<Option<string>> = Vec.withCapacity(tokensArr.len())
    var i: uint = 0
    while i < tokensArr.len() {
        let tok = tokensArr[i].clone()
        if !vocab.containsKey(tok.asStr()) {
            vocab.insert(tok.clone(), i as uint32)
        }
        idToToken.push(Some(tok))
        i += 1
    }

    // Parse token_type array to register Control (special=true) and UserDefined (special=false) added tokens
    var addedTokens: Vec<AddedToken> = Vec.new()
    var hasByteTokens = false
    if let Some(types) = header.getI32Array("tokenizer.ggml.token_type") {
        var ti: uint = 0
        while ti < types.len() && ti < tokensArr.len() {
            let tt = types[ti]
            if tt == GGUF_TOKEN_CONTROL {
                addedTokens.push(AddedToken.new(ti as uint32, tokensArr[ti].asStr(), true))
            } else if tt == GGUF_TOKEN_USER_DEFINED {
                addedTokens.push(AddedToken.new(ti as uint32, tokensArr[ti].asStr(), false))
            } else if tt == GGUF_TOKEN_BYTE {
                hasByteTokens = true
            }
            ti += 1
        }
    }

    // Special token IDs
    var specialTokens = SpecialTokens.empty()
    specialTokens.bosId = header.getU32("tokenizer.ggml.bos_token_id")
    specialTokens.eosId = header.getU32("tokenizer.ggml.eos_token_id")
    specialTokens.unkId = header.getU32("tokenizer.ggml.unknown_token_id")
    specialTokens.sepId = header.getU32("tokenizer.ggml.separator_token_id")
    specialTokens.padId = header.getU32("tokenizer.ggml.padding_token_id")
    specialTokens.eotId = header.getU32("tokenizer.ggml.eot_token_id")
    specialTokens.eomId = header.getU32("tokenizer.ggml.eom_token_id")
    specialTokens.maskId = header.getU32("tokenizer.ggml.mask_token_id")

    let chatTemplate = header.getString("tokenizer.chat_template").map(func(s) { String.from(s) })
    let ignoreMerges = header.getBool("tokenizer.ggml.ignore_merges").unwrapOr(false)

    // Defaults depend on GGUF model kind
    let isSpmLike = modelKind == "llama" || modelKind == "t5"
    let addBos = header.getBool("tokenizer.ggml.add_bos_token").unwrapOr(isSpmLike)
    let addEos = header.getBool("tokenizer.ggml.add_eos_token").unwrapOr(false)
    let addSpacePrefix = header.getBool("tokenizer.ggml.add_space_prefix").unwrapOr(isSpmLike)

    let bosTok = specialTokens.bosId
        .andThen(func(id) { if (id as uint) < tokensArr.len() { Some(tokensArr[id as uint].clone()) } else { None } })
        .unwrapOr(String.new())
    let eosTok = specialTokens.eosId
        .andThen(func(id) { if (id as uint) < tokensArr.len() { Some(tokensArr[id as uint].clone()) } else { None } })
        .unwrapOr(String.new())

    let postProcessor = if addBos || addEos {
        PostProcessor.BosEos {
            bosId: specialTokens.bosId,
            bosToken: bosTok,
            eosId: specialTokens.eosId,
            eosToken: eosTok,
            addBos,
            addEos,
        }
    } else {
        PostProcessor.None
    }

    match modelKind {
        "gpt2" => {
            let merges = buildGgufMergeMap(header.getStringArray("tokenizer.ggml.merges"), &vocab)
            let preTokenizer = buildGgufGpt2PreTokenizer(preName, opts.strictPreTokenizer)?
            let model = TokenModel.Bpe(BpeModel.newRank(
                vocab.clone(),
                idToToken.clone(),
                merges,
                specialTokens.unkId,
                None,
                None,
                false,
                hasByteTokens,
                ignoreMerges,
            ))
            let decoder = Decoder.ByteLevel
            Ok(Tokenizer.newInternal(
                model,
                vocab,
                idToToken,
                Vec.new(),
                addedTokens,
                Normalizer.None,
                preTokenizer,
                postProcessor,
                decoder,
                specialTokens,
                chatTemplate,
            ))
        }
        "llama" => {
            let prependScheme = if addSpacePrefix { PrependScheme.Always } else { PrependScheme.Never }
            let preTokenizer = PreTokenizer.Metaspace { replacement: '▁', prependScheme, split: false }
            let decoder = Decoder.Sequence(vec[
                Decoder.ByteFallback,
                Decoder.Metaspace { replacement: '▁', prependScheme },
            ])
            let model = match header.getStringArray("tokenizer.ggml.merges") {
                Some(mArr) if !mArr.isEmpty() => {
                    let merges = buildGgufMergeMap(Some(mArr), &vocab)
                    TokenModel.Bpe(BpeModel.newRank(
                        vocab.clone(),
                        idToToken.clone(),
                        merges,
                        specialTokens.unkId,
                        None,
                        None,
                        false,
                        true,
                        ignoreMerges,
                    ))
                }
                _ => {
                    let scores: Vec<float32> = match header.getF32Array("tokenizer.ggml.scores") {
                        Some(s) => {
                            var v: Vec<float32> = Vec.withCapacity(s.len())
                            var si: uint = 0
                            while si < s.len() { v.push(s[si]); si += 1 }
                            v
                        }
                        None => vec[0.0 as float32; tokensArr.len()]
                    }
                    TokenModel.Bpe(BpeModel.newScore(
                        vocab.clone(),
                        idToToken.clone(),
                        scores,
                        specialTokens.unkId,
                        true,
                        ignoreMerges,
                    ))
                }
            }
            Ok(Tokenizer.newInternal(
                model,
                vocab,
                idToToken,
                Vec.new(),
                addedTokens,
                Normalizer.None,
                preTokenizer,
                postProcessor,
                decoder,
                specialTokens,
                chatTemplate,
            ))
        }
        "t5" => {
            let prependScheme = if addSpacePrefix { PrependScheme.Always } else { PrependScheme.Never }
            let scoresSlice = header.getF32Array("tokenizer.ggml.scores")
            var pieces: Vec<(string, float64)> = Vec.withCapacity(tokensArr.len())
            var pi: uint = 0
            while pi < tokensArr.len() {
                let sc: float64 = match scoresSlice {
                    Some(s) if pi < s.len() => s[pi] as float64
                    _ => 0.0
                }
                pieces.push((tokensArr[pi].clone(), sc))
                pi += 1
            }
            let unkId = specialTokens.unkId.unwrapOr(0)
            let model = TokenModel.Unigram(UnigramModel.build(pieces.asSlice(), unkId, &vocab, true))
            let preTokenizer = PreTokenizer.Metaspace { replacement: '▁', prependScheme, split: false }
            let decoder = Decoder.Sequence(vec[
                Decoder.ByteFallback,
                Decoder.Metaspace { replacement: '▁', prependScheme },
            ])
            Ok(Tokenizer.newInternal(
                model,
                vocab,
                idToToken,
                Vec.new(),
                addedTokens,
                Normalizer.None,
                preTokenizer,
                postProcessor,
                decoder,
                specialTokens,
                chatTemplate,
            ))
        }
        "bert" => {
            let unkId = specialTokens.unkId.unwrapOr(0)
            let model = TokenModel.WordPiece(WordPieceModel.new(
                vocab.clone(),
                unkId,
                String.from("##"),
                100,
            ))
            let normalizer = Normalizer.Bert {
                cleanText: true,
                handleChineseChars: true,
                stripAccents: true,
                lowercase: true,
            }
            let decoder = Decoder.WordPiece { prefix: String.from("##"), cleanup: true }
            Ok(Tokenizer.newInternal(
                model,
                vocab,
                idToToken,
                Vec.new(),
                addedTokens,
                normalizer,
                PreTokenizer.Bert,
                postProcessor,
                decoder,
                specialTokens,
                chatTemplate,
            ))
        }
        other => Err(Error.new(ErrorKind.UnsupportedModel, format("unsupported GGUF tokenizer.ggml.model `{other}`")))
    }
}

func buildGgufMergeMap(mergesOpt: Option<&[string]>, vocab: &HashMap<string, uint32>) -> HashMap<uint64, (uint32, uint32)> {
    var out: HashMap<uint64, (uint32, uint32)> = HashMap.new()
    let Some(mArr) = mergesOpt else { return out }
    var rank: uint32 = 0
    var i: uint = 0
    while i < mArr.len() {
        let s = mArr[i].asStr()
        let b = s.asBytes()
        var sp: Option<uint> = None
        var j: uint = 0
        while j < b.len() {
            if b[j] == b' ' {
                sp = Some(j)
                break
            }
            j += 1
        }
        if let Some(pos) = sp {
            let a = &s[0..pos]
            let right = &s[pos + 1..b.len()]
            if let (Some(lid), Some(rid)) = (vocab.get(a), vocab.get(right)) {
                var merged = String.withCapacity(a.len() + right.len())
                merged.pushStr(a)
                merged.pushStr(right)
                if let Some(mid) = vocab.get(merged.asStr()) {
                    let k = pairKey(*lid, *rid)
                    if !out.containsKey(&k) {
                        out.insert(k, (rank, *mid))
                    }
                }
            }
        }
        rank += 1
        i += 1
    }
    out
}

func buildGgufGpt2PreTokenizer(preName: &string, strict: bool) -> Result<PreTokenizer> {
    let pattern: &string = match preName {
        "llama3" | "llama-bpe" | "llama-v3" | "falcon3" | "pixtral" => LLAMA3_REGEX
        "qwen2" | "qwen3" | "deepseek-r1-qwen" | "stablelm2" => QWEN2_REGEX
        "o200k_base" | "gpt-4o" | "gpt-oss" => O200K_REGEX
        "tekken" | "mistral-v7" => TEKKEN_REGEX
        "deepseek-llm" | "deepseek-coder" | "deepseek3" => DEEPSEEK_REGEX
        "default" | "gpt-2" | "mpt" | "smaug-bpe" | "phi3" | "command-r" | "gemma" | "gemma2" | "gemma3" => GPT2_REGEX
        other => {
            if strict {
                return Err(Error.new(
                    ErrorKind.UnsupportedPreTokenizer,
                    format("unsupported GGUF tokenizer.ggml.pre `{other}`"),
                ))
            }
            GPT2_REGEX
        }
    }
    let re = compilePreRegex(pattern)?
    Ok(PreTokenizer.Sequence(vec[
        PreTokenizer.SplitRegex { regex: re, behavior: SplitBehavior.Isolated, invert: false },
        PreTokenizer.ByteLevel { addPrefixSpace: false, trimOffsets: false, useRegex: false, regex: None },
    ]))
}
