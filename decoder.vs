/// Token-to-byte / token-to-UTF-8 decoders for BPE, SentencePiece, Unigram, WordPiece, and Tiktoken.
package tokenizer

@derive(Clone, Debug)
internal enum Decoder {
    None
    Sequence(Vec<Decoder>)
    ByteLevel
    ByteFallback
    Metaspace { replacement: char; prependScheme: PrependScheme }
    Replace { pattern: string; content: string }
    Strip { content: char; start: uint; stop: uint }
    Fuse
    WordPiece { prefix: string; cleanup: bool }
    RawBytes
}

/// Piece flowing through decoder stages (either UTF-8 text or raw bytes from ByteLevel/ByteFallback/RawBytes).
internal enum DecodedChunk {
    Text(string)
    Bytes(Vec<uint8>)
}

implement Decoder {
    /// Decodes a sequence of token pieces into raw output bytes.
    /// `isFirstInStream` controls whether the first piece may strip a leading `Metaspace` / `Strip` prefix.
    internal func decodeToBytes(
        &self,
        tokens: &[string],
        rawPieces: Option<&[Vec<uint8>]>,
        isFirstInStream: bool,
    ) -> Vec<uint8> {
        if let Some(raws) = rawPieces {
            var out: Vec<uint8> = Vec.new()
            var i: uint = 0
            while i < raws.len() {
                let slice = raws[i].asSlice()
                var j: uint = 0
                while j < slice.len() {
                    out.push(slice[j])
                    j += 1
                }
                i += 1
            }
            return out
        }

        var chunks: Vec<DecodedChunk> = Vec.withCapacity(tokens.len())
        var i: uint = 0
        while i < tokens.len() {
            chunks.push(DecodedChunk.Text(tokens[i].clone()))
            i += 1
        }

        let finalChunks = self.apply(chunks, isFirstInStream)
        var out: Vec<uint8> = Vec.new()
        var ci: uint = 0
        while ci < finalChunks.len() {
            match &finalChunks[ci] {
                DecodedChunk.Text(s) => {
                    let b = s.asBytes()
                    var k: uint = 0
                    while k < b.len() { out.push(b[k]); k += 1 }
                }
                DecodedChunk.Bytes(b) => {
                    var k: uint = 0
                    while k < b.len() { out.push(b[k]); k += 1 }
                }
            }
            ci += 1
        }
        out
    }

    func apply(&self, chunks: Vec<DecodedChunk>, isFirstInStream: bool) -> Vec<DecodedChunk> {
        if chunks.isEmpty() {
            return chunks
        }
        match self {
            Decoder.None | Decoder.RawBytes => chunks
            Decoder.Sequence(steps) => {
                var cur = chunks
                var i: uint = 0
                while i < steps.len() {
                    cur = steps[i].apply(cur, isFirstInStream)
                    i += 1
                }
                cur
            }
            Decoder.ByteLevel => {
                var out: Vec<DecodedChunk> = Vec.withCapacity(chunks.len())
                var i: uint = 0
                while i < chunks.len() {
                    match &chunks[i] {
                        DecodedChunk.Text(s) => {
                            var raw: Vec<uint8> = Vec.withCapacity(s.len())
                            byteLevelToBytes(s.asStr(), &mut raw)
                            out.push(DecodedChunk.Bytes(raw))
                        }
                        DecodedChunk.Bytes(b) => out.push(DecodedChunk.Bytes(b.clone()))
                    }
                    i += 1
                }
                out
            }
            Decoder.ByteFallback => {
                var out: Vec<DecodedChunk> = Vec.withCapacity(chunks.len())
                var i: uint = 0
                while i < chunks.len() {
                    match &chunks[i] {
                        DecodedChunk.Text(s) => {
                            match parseByteFallbackToken(s.asStr()) {
                                Some(b) => out.push(DecodedChunk.Bytes(vec[b]))
                                None => out.push(DecodedChunk.Text(s.clone()))
                            }
                        }
                        DecodedChunk.Bytes(b) => out.push(DecodedChunk.Bytes(b.clone()))
                    }
                    i += 1
                }
                out
            }
            Decoder.Metaspace { replacement, prependScheme } => {
                var out: Vec<DecodedChunk> = Vec.withCapacity(chunks.len())
                var i: uint = 0
                while i < chunks.len() {
                    match &chunks[i] {
                        DecodedChunk.Text(s) => {
                            var rep = String.withCapacity(s.len())
                            var firstCharInPiece = true
                            let stripFirst = isFirstInStream && i == 0 && (*prependScheme != PrependScheme.Never)
                            for ch in s.chars() {
                                if ch == *replacement {
                                    if firstCharInPiece && stripFirst {
                                        // Drop the prepended metaspace on the very first token
                                    } else {
                                        rep.push(' ')
                                    }
                                } else {
                                    rep.push(ch)
                                }
                                firstCharInPiece = false
                            }
                            out.push(DecodedChunk.Text(rep))
                        }
                        DecodedChunk.Bytes(b) => out.push(DecodedChunk.Bytes(b.clone()))
                    }
                    i += 1
                }
                out
            }
            Decoder.Replace { pattern, content } => {
                var out: Vec<DecodedChunk> = Vec.withCapacity(chunks.len())
                var i: uint = 0
                while i < chunks.len() {
                    match &chunks[i] {
                        DecodedChunk.Text(s) => {
                            out.push(DecodedChunk.Text(replaceLiteralAll(s.asStr(), pattern.asStr(), content.asStr())))
                        }
                        DecodedChunk.Bytes(b) => out.push(DecodedChunk.Bytes(b.clone()))
                    }
                    i += 1
                }
                out
            }
            Decoder.Strip { content, start, stop } => {
                var out: Vec<DecodedChunk> = Vec.withCapacity(chunks.len())
                var i: uint = 0
                while i < chunks.len() {
                    match &chunks[i] {
                        DecodedChunk.Text(s) => {
                            let stripped = stripEdgeChars(
                                s.asStr(),
                                *content,
                                if isFirstInStream && i == 0 { *start } else { 0 },
                                *stop,
                            )
                            out.push(DecodedChunk.Text(stripped))
                        }
                        DecodedChunk.Bytes(b) => out.push(DecodedChunk.Bytes(b.clone()))
                    }
                    i += 1
                }
                out
            }
            Decoder.Fuse => {
                // Fuse adjacent Text chunks into one Text chunk; leave Bytes intact for UTF-8 completion
                var out: Vec<DecodedChunk> = Vec.new()
                var i: uint = 0
                while i < chunks.len() {
                    match &chunks[i] {
                        DecodedChunk.Text(s) => {
                            let merged = if !out.isEmpty() {
                                match &mut out[out.len() - 1] {
                                    DecodedChunk.Text(prev) => {
                                        prev.pushStr(s.asStr())
                                        true
                                    }
                                    DecodedChunk.Bytes(_) => false
                                }
                            } else {
                                false
                            }
                            if !merged {
                                out.push(DecodedChunk.Text(s.clone()))
                            }
                        }
                        DecodedChunk.Bytes(b) => {
                            let merged = if !out.isEmpty() {
                                match &mut out[out.len() - 1] {
                                    DecodedChunk.Bytes(prev) => {
                                        var k: uint = 0
                                        while k < b.len() { prev.push(b[k]); k += 1 }
                                        true
                                    }
                                    DecodedChunk.Text(_) => false
                                }
                            } else {
                                false
                            }
                            if !merged {
                                out.push(DecodedChunk.Bytes(b.clone()))
                            }
                        }
                    }
                    i += 1
                }
                out
            }
            Decoder.WordPiece { prefix, cleanup } => {
                var out = String.new()
                var i: uint = 0
                while i < chunks.len() {
                    let s = match &chunks[i] {
                        DecodedChunk.Text(t) => t.asStr()
                        DecodedChunk.Bytes(_) => { i += 1; continue }
                    }
                    let isFirst = isFirstInStream && i == 0
                    if !isFirst && s.startsWith(prefix.asStr()) {
                        out.pushStr(&s[prefix.len()..s.len()])
                    } else if isFirst {
                        out.pushStr(s)
                    } else {
                        out.push(' ')
                        out.pushStr(s)
                    }
                    i += 1
                }
                if *cleanup {
                    out = cleanupWordPieceSpaces(out.asStr())
                }
                vec[DecodedChunk.Text(out)]
            }
        }
    }
}

func stripEdgeChars(s: &string, target: char, maxStart: uint, maxStop: uint) -> string {
    var startPos: uint = 0
    var removedStart: uint = 0
    while removedStart < maxStart && startPos < s.len() {
        let next = nextCharBoundary(s, startPos)
        match firstChar(&s[startPos..next]) {
            Some(ch) if ch == target => {
                startPos = next
                removedStart += 1
            }
            _ => break
        }
    }
    var endPos = s.len()
    var removedStop: uint = 0
    while removedStop < maxStop && endPos > startPos {
        let prev = prevCharBoundary(s, endPos)
        match firstChar(&s[prev..endPos]) {
            Some(ch) if ch == target => {
                endPos = prev
                removedStop += 1
            }
            _ => break
        }
    }
    String.from(&s[startPos..endPos])
}

func cleanupWordPieceSpaces(s: &string) -> string {
    var out = replaceLiteralAll(s, " .", ".")
    out = replaceLiteralAll(out.asStr(), " ?", "?")
    out = replaceLiteralAll(out.asStr(), " !", "!")
    out = replaceLiteralAll(out.asStr(), " ,", ",")
    out = replaceLiteralAll(out.asStr(), " ' ", "'")
    out = replaceLiteralAll(out.asStr(), " n't", "n't")
    out = replaceLiteralAll(out.asStr(), " 'm", "'m")
    out = replaceLiteralAll(out.asStr(), " 's", "'s")
    out = replaceLiteralAll(out.asStr(), " 've", "'ve")
    out = replaceLiteralAll(out.asStr(), " 're", "'re")
    out
}

/// Decodes raw bytes into UTF-8 text:
/// - When `allowTrailingIncomplete` is `true`, stops before an incomplete UTF-8 sequence
///   at the end of `bytes` and returns `(decodedText, consumedByteCount)`.
/// - Truly invalid interior byte sequences (or trailing incomplete bytes when
///   `allowTrailingIncomplete` is `false`) are replaced with `U+FFFD`.
internal func decodeUtf8StreamBytes(bytes: &[uint8], allowTrailingIncomplete: bool) -> (string, uint) {
    var out = String.withCapacity(bytes.len())
    var i: uint = 0
    let n = bytes.len()

    while i < n {
        let b0 = bytes[i]
        if b0 < 0x80 {
            out.push(b0 as char)
            i += 1
            continue
        }
        // Determine expected sequence length
        let expected: uint = if (b0 & 0xE0) == 0xC0 {
            2
        } else if (b0 & 0xF0) == 0xE0 {
            3
        } else if (b0 & 0xF8) == 0xF0 {
            4
        } else {
            // Invalid leading byte
            out.push('\u{FFFD}')
            i += 1
            continue
        }

        // Check if incomplete at end of buffer
        if i + expected > n {
            // Verify available continuation bytes are valid so far
            var validPrefix = true
            var k: uint = 1
            while i + k < n {
                if (bytes[i + k] & 0xC0) != 0x80 {
                    validPrefix = false
                    break
                }
                k += 1
            }
            if allowTrailingIncomplete && validPrefix {
                return (out, i)
            }
            out.push('\u{FFFD}')
            i += 1
            continue
        }

        // Validate continuation bytes & overlong / surrogate / max codepoint rules
        var valid = true
        var k: uint = 1
        while k < expected {
            if (bytes[i + k] & 0xC0) != 0x80 {
                valid = false
                break
            }
            k += 1
        }
        if !valid {
            out.push('\u{FFFD}')
            i += 1
            continue
        }

        let cp: uint32 = if expected == 2 {
            (((b0 & 0x1F) as uint32) << 6) | ((bytes[i + 1] & 0x3F) as uint32)
        } else if expected == 3 {
            (((b0 & 0x0F) as uint32) << 12)
                | (((bytes[i + 1] & 0x3F) as uint32) << 6)
                | ((bytes[i + 2] & 0x3F) as uint32)
        } else {
            (((b0 & 0x07) as uint32) << 18)
                | (((bytes[i + 1] & 0x3F) as uint32) << 12)
                | (((bytes[i + 2] & 0x3F) as uint32) << 6)
                | ((bytes[i + 3] & 0x3F) as uint32)
        }

        let minCp: uint32 = if expected == 2 { 0x80 } else if expected == 3 { 0x800 } else { 0x10000 }
        let ok = cp >= minCp && cp <= 0x10FFFF && !(cp >= 0xD800 && cp <= 0xDFFF)
        if ok {
            if let Some(ch) = char.fromU32(cp) {
                out.push(ch)
                i += expected
                continue
            }
        }
        out.push('\u{FFFD}')
        i += 1
    }

    (out, n)
}
