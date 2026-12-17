/// Tiktoken (`*.tiktoken`) rank-file loader, built-in base64 decoder, and presets.
package tokenizer

import { HashMap } from "collections"

@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum TiktokenPreset {
    O200kBase
    Cl100kBase
    Llama3
    R50kBase
    P50kBase
}

@derive(Clone, Debug)
public struct TiktokenConfig {
    public pattern: string
    public specialTokens: Vec<(string, uint32)>
}

implement TiktokenConfig {
    public func new(pattern: &string) -> TiktokenConfig {
        TiktokenConfig {
            pattern: String.from(pattern),
            specialTokens: Vec.new(),
        }
    }

    public func withSpecialToken(var self, token: &string, id: uint32) -> TiktokenConfig {
        self.specialTokens.push((String.from(token), id))
        self
    }
}

implement TiktokenPreset {
    public func config(&self) -> Result<TiktokenConfig> {
        match *self {
            TiktokenPreset.O200kBase => Ok(TiktokenConfig.new(O200K_REGEX)
                .withSpecialToken("<|endoftext|>", 199999)
                .withSpecialToken("<|endofprompt|>", 200018))
            TiktokenPreset.Cl100kBase => Ok(TiktokenConfig.new(LLAMA3_REGEX)
                .withSpecialToken("<|endoftext|>", 100257)
                .withSpecialToken("<|fim_prefix|>", 100258)
                .withSpecialToken("<|fim_middle|>", 100259)
                .withSpecialToken("<|fim_suffix|>", 100260)
                .withSpecialToken("<|endofprompt|>", 100276))
            TiktokenPreset.Llama3 => Ok(TiktokenConfig.new(LLAMA3_REGEX)
                .withSpecialToken("<|begin_of_text|>", 128000)
                .withSpecialToken("<|end_of_text|>", 128001)
                .withSpecialToken("<|start_header_id|>", 128006)
                .withSpecialToken("<|end_header_id|>", 128007)
                .withSpecialToken("<|eot_id|>", 128009))
            TiktokenPreset.R50kBase => Ok(TiktokenConfig.new(GPT2_REGEX)
                .withSpecialToken("<|endoftext|>", 50256))
            TiktokenPreset.P50kBase => Ok(TiktokenConfig.new(GPT2_REGEX)
                .withSpecialToken("<|endoftext|>", 50256))
        }
    }
}

internal func loadFromTiktoken(contents: &string, config: &TiktokenConfig) -> Result<Tokenizer> {
    var rawVocab: HashMap<Vec<uint8>, uint32> = HashMap.new()
    var vocab: HashMap<string, uint32> = HashMap.new()
    var maxId: uint = 0
    var entries: Vec<(Vec<uint8>, uint32)> = Vec.new()

    // Parse lines: `<base64> <rank>`
    let bytes = contents.asBytes()
    var lineStart: uint = 0
    while lineStart < bytes.len() {
        var lineEnd = lineStart
        while lineEnd < bytes.len() && bytes[lineEnd] != b'\n' {
            lineEnd += 1
        }
        var trimmedEnd = lineEnd
        if trimmedEnd > lineStart && bytes[trimmedEnd - 1] == b'\r' {
            trimmedEnd -= 1
        }
        let line = &contents[lineStart..trimmedEnd]
        if !line.isEmpty() {
            // Split on first ASCII space
            let lb = line.asBytes()
            var sp: Option<uint> = None
            var j: uint = 0
            while j < lb.len() {
                if lb[j] == b' ' {
                    sp = Some(j)
                    break
                }
                j += 1
            }
            let Some(pos) = sp else {
                return Err(Error.new(ErrorKind.InvalidFormat, format("malformed tiktoken line: `{line}`")))
            }
            let b64 = &line[0..pos]
            let rankStr = &line[pos + 1..lb.len()]
            let tokenBytes = decodeBase64(b64)?
            let rank = match rankStr.parse<uint32>() {
                Ok(r) => r
                Err(_) => return Err(Error.new(ErrorKind.InvalidFormat, format("invalid tiktoken rank `{rankStr}`")))
            }
            if (rank as uint) >= DEFAULT_MAX_VOCAB_SIZE {
                return Err(Error.new(ErrorKind.LimitExceeded, format("tiktoken rank {rank} exceeds max limit")))
            }
            if (rank as uint) + 1 > maxId {
                maxId = (rank as uint) + 1
            }
            entries.push((tokenBytes, rank))
        }
        lineStart = if lineEnd < bytes.len() { lineEnd + 1 } else { bytes.len() }
    }

    var si: uint = 0
    while si < config.specialTokens.len() {
        let (_, sid) = &config.specialTokens[si]
        if (*sid as uint) >= DEFAULT_MAX_VOCAB_SIZE {
            return Err(Error.new(ErrorKind.LimitExceeded, format("tiktoken special id {sid} exceeds max limit")))
        }
        if (*sid as uint) + 1 > maxId {
            maxId = (*sid as uint) + 1
        }
        si += 1
    }

    var rawIdToBytes: Vec<Option<Vec<uint8>>> = vec[None; maxId]
    var idToToken: Vec<Option<string>> = vec[None; maxId]

    var ei: uint = 0
    while ei < entries.len() {
        let (tb, rank) = &entries[ei]
        let (displayStr, _) = decodeUtf8StreamBytes(tb.asSlice(), false)
        rawVocab.insert(tb.clone(), *rank)
        rawIdToBytes[*rank as uint] = Some(tb.clone())
        idToToken[*rank as uint] = Some(displayStr.clone())
        if !vocab.containsKey(displayStr.asStr()) {
            vocab.insert(displayStr, *rank)
        }
        ei += 1
    }

    var addedTokens: Vec<AddedToken> = Vec.withCapacity(config.specialTokens.len())
    var specialTokens = SpecialTokens.empty()
    si = 0
    while si < config.specialTokens.len() {
        let (tok, sid) = &config.specialTokens[si]
        rawIdToBytes[*sid as uint] = Some(bytesToVec(tok.asBytes()))
        idToToken[*sid as uint] = Some(tok.clone())
        vocab.insert(tok.clone(), *sid)
        addedTokens.push(AddedToken.new(*sid, tok.asStr(), true))
        si += 1
    }
    inferSpecialsFromVocab(&vocab, &mut specialTokens)

    let re = compilePreRegex(config.pattern.asStr())?
    let preTokenizer = PreTokenizer.SplitRegex {
        regex: re,
        behavior: SplitBehavior.Isolated,
        invert: false,
    }
    let model = TokenModel.Bpe(BpeModel.newRawBytes(
        rawVocab,
        rawIdToBytes.clone(),
        idToToken.clone(),
    ))

    Ok(Tokenizer.newInternal(
        model,
        vocab,
        idToToken,
        rawIdToBytes,
        addedTokens,
        Normalizer.None,
        preTokenizer,
        PostProcessor.None,
        Decoder.RawBytes,
        specialTokens,
        None,
    ))
}

internal func decodeBase64(input: &string) -> Result<Vec<uint8>> {
    let b = input.asBytes()
    if b.len() % 4 != 0 {
        return Err(Error.new(ErrorKind.InvalidBase64, format("base64 length {} is not a multiple of 4", b.len())))
    }
    var out: Vec<uint8> = Vec.withCapacity((b.len() / 4) * 3)
    var i: uint = 0
    while i < b.len() {
        let c0 = b64Val(b[i])?
        let c1 = b64Val(b[i + 1])?
        let pad2 = b[i + 2] == b'='
        let pad3 = b[i + 3] == b'='
        if pad2 && !pad3 {
            return Err(Error.new(ErrorKind.InvalidBase64, String.from("invalid base64 padding")))
        }
        let c2 = if pad2 { 0 } else { b64Val(b[i + 2])? }
        let c3 = if pad3 { 0 } else { b64Val(b[i + 3])? }

        out.push((c0 << 2) | (c1 >> 4))
        if !pad2 {
            out.push(((c1 & 0x0F) << 4) | (c2 >> 2))
        }
        if !pad3 {
            out.push(((c2 & 0x03) << 6) | c3)
        }
        i += 4
    }
    Ok(out)
}

func b64Val(c: uint8) -> Result<uint8> {
    if c >= b'A' && c <= b'Z' { return Ok(c - b'A') }
    if c >= b'a' && c <= b'z' { return Ok(c - b'a' + 26) }
    if c >= b'0' && c <= b'9' { return Ok(c - b'0' + 52) }
    if c == b'+' { return Ok(62) }
    if c == b'/' { return Ok(63) }
    Err(Error.new(ErrorKind.InvalidBase64, format("invalid base64 byte 0x{c:02x}")))
}
