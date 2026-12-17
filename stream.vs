/// Stateful streaming UTF-8 detokenizer for token-by-token LLM generation.
package tokenizer

/// Incrementally decodes token IDs into valid UTF-8 text chunks.
///
/// Buffers incomplete multi-byte UTF-8 sequences (e.g., 4-byte emoji or CJK
/// characters split across multiple BPE / `<0xNN>` tokens) so `step()` never
/// emits premature `U+FFFD` replacement characters mid-character.
public struct DecodeStream<a> {
    tokenizer: &a Tokenizer
    skipSpecialTokens: bool
    emittedAnyToken: bool
    pendingBytes: Vec<uint8>
}

implement<a> DecodeStream<a> {
    internal func new(tokenizer: &a Tokenizer, skipSpecialTokens: bool) -> DecodeStream<a> {
        DecodeStream {
            tokenizer,
            skipSpecialTokens,
            emittedAnyToken: false,
            pendingBytes: Vec.new(),
        }
    }

    /// Feeds one generated token ID. Returns `Ok(Some(chunk))` as soon as newly
    /// completed valid UTF-8 text is available, or `Ok(None)` while waiting for
    /// the remaining bytes of a split UTF-8 character (or skipped special token).
    public func step(&mut self, id: uint32) -> Result<Option<string>> {
        if !self.tokenizer.containsId(id) {
            return Err(Error.new(
                ErrorKind.UnknownTokenId,
                format("token id {id} is out of vocabulary range"),
            ))
        }
        if self.skipSpecialTokens && self.tokenizer.isSpecialToken(id) {
            return Ok(None)
        }

        let isFirst = !self.emittedAnyToken
        self.emittedAnyToken = true

        let bytes = self.tokenizer.decodeSingleTokenToBytes(id, isFirst)?
        var i: uint = 0
        while i < bytes.len() {
            self.pendingBytes.push(bytes[i])
            i += 1
        }

        let (text, consumed) = decodeUtf8StreamBytes(self.pendingBytes.asSlice(), true)
        if consumed > 0 {
            if consumed == self.pendingBytes.len() {
                self.pendingBytes.clear()
            } else {
                var rem: Vec<uint8> = Vec.withCapacity(self.pendingBytes.len() - consumed)
                var j = consumed
                while j < self.pendingBytes.len() {
                    rem.push(self.pendingBytes[j])
                    j += 1
                }
                self.pendingBytes = rem
            }
        }
        if text.isEmpty() {
            Ok(None)
        } else {
            Ok(Some(text))
        }
    }

    /// Flushes any trailing incomplete UTF-8 bytes at end-of-stream (lossily
    /// replacing truly truncated bytes with `U+FFFD`).
    public func flush(&mut self) -> string {
        if self.pendingBytes.isEmpty() {
            return String.new()
        }
        let (text, _) = decodeUtf8StreamBytes(self.pendingBytes.asSlice(), false)
        self.pendingBytes.clear()
        text
    }

    /// Resets the stream for reuse on a new generation sequence.
    public func reset(&mut self) {
        self.emittedAnyToken = false
        self.pendingBytes.clear()
    }
}
