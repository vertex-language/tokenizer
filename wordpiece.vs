/// WordPiece (`##`) and WordLevel tokenization models.
package tokenizer

import { HashMap } from "collections"

internal struct WordPieceModel {
    vocab: HashMap<string, uint32>
    unkId: uint32
    continuingSubwordPrefix: string
    maxInputCharsPerWord: uint
}

implement WordPieceModel {
    internal func new(
        vocab: HashMap<string, uint32>,
        unkId: uint32,
        continuingSubwordPrefix: string,
        maxInputCharsPerWord: uint,
    ) -> WordPieceModel {
        WordPieceModel {
            vocab,
            unkId,
            continuingSubwordPrefix,
            maxInputCharsPerWord,
        }
    }

    internal func encodePiece(&self, piece: &string) -> Vec<uint32> {
        if piece.isEmpty() {
            return Vec.new()
        }
        // Collect character byte boundaries
        var bounds: Vec<uint> = Vec.withCapacity(piece.len() + 1)
        var pos: uint = 0
        while pos < piece.len() {
            bounds.push(pos)
            pos = nextCharBoundary(piece, pos)
        }
        bounds.push(piece.len())
        let charCount = bounds.len() - 1

        if charCount > self.maxInputCharsPerWord {
            return vec[self.unkId]
        }

        var out: Vec<uint32> = Vec.new()
        var startIdx: uint = 0
        var candidate = String.withCapacity(piece.len() + self.continuingSubwordPrefix.len())

        while startIdx < charCount {
            var endIdx = charCount
            var matched: Option<uint32> = None

            while startIdx < endIdx {
                candidate.clear()
                if startIdx > 0 {
                    candidate.pushStr(self.continuingSubwordPrefix.asStr())
                }
                candidate.pushStr(&piece[bounds[startIdx]..bounds[endIdx]])
                if let Some(id) = self.vocab.get(candidate.asStr()) {
                    matched = Some(*id)
                    break
                }
                endIdx -= 1
            }

            match matched {
                Some(id) => {
                    out.push(id)
                    startIdx = endIdx
                }
                None => {
                    return vec[self.unkId]
                }
            }
        }
        out
    }
}

internal struct WordLevelModel {
    vocab: HashMap<string, uint32>
    unkId: Option<uint32>
}

implement WordLevelModel {
    internal func new(vocab: HashMap<string, uint32>, unkId: Option<uint32>) -> WordLevelModel {
        WordLevelModel { vocab, unkId }
    }

    internal func encodePiece(&self, piece: &string) -> Vec<uint32> {
        if let Some(id) = self.vocab.get(piece) {
            return vec[*id]
        }
        match self.unkId {
            Some(uid) => vec[uid]
            None => Vec.new()
        }
    }
}
