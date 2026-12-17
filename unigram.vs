/// Unigram (SentencePiece LM) Viterbi tokenizer using a byte-level prefix trie.
package tokenizer

import { HashMap } from "collections"

struct UnigramTrieNode {
    edges: Vec<(uint8, uint)>
    entry: Option<(uint32, float64)> // (tokenId, score)
}

internal struct UnigramModel {
    nodes: Vec<UnigramTrieNode>
    unkId: uint32
    unkScore: float64
    byteFallbackIds: [Option<uint32>; 256]
    byteFallback: bool
}

implement UnigramModel {
    internal func build(
        pieces: &[(string, float64)],
        unkId: uint32,
        vocab: &HashMap<string, uint32>,
        byteFallback: bool,
    ) -> UnigramModel {
        var nodes: Vec<UnigramTrieNode> = Vec.withCapacity(pieces.len() + 1)
        nodes.push(UnigramTrieNode { edges: Vec.new(), entry: None })

        var minScore: float64 = 0.0
        var i: uint = 0
        while i < pieces.len() {
            let tok = &pieces[i].0
            let score = pieces[i].1
            if score < minScore {
                minScore = score
            }
            if !tok.isEmpty() {
                insertUnigramPiece(&mut nodes, tok.asBytes(), i as uint32, score)
            }
            i += 1
        }

        let fb = buildByteFallbackTable(vocab)
        UnigramModel {
            nodes,
            unkId,
            unkScore: minScore - 10.0,
            byteFallbackIds: fb,
            byteFallback,
        }
    }

    internal func encodePiece(&self, piece: &string) -> Vec<uint32> {
        if piece.isEmpty() {
            return Vec.new()
        }
        let bytes = piece.asBytes()
        let n = bytes.len()
        let negInf: float64 = -1.0e300

        var bestScore: Vec<float64> = vec[negInf; n + 1]
        var bestPrev: Vec<uint> = vec[0; n + 1]
        var bestId: Vec<uint32> = vec[self.unkId; n + 1]
        var usedByteFallback: Vec<bool> = vec[false; n + 1]
        bestScore[0] = 0.0

        var pos: uint = 0
        while pos < n {
            let nextChar = nextCharBoundary(piece, pos)
            if bestScore[pos] <= negInf / 2.0 {
                pos = nextChar
                continue
            }

            // Walk prefix trie from `pos`
            var cur: uint = 0
            var scan = pos
            var foundAny = false
            while scan < n {
                match findUnigramEdge(&self.nodes[cur], bytes[scan]) {
                    Some(nxt) => {
                        cur = nxt
                        scan += 1
                        if let Some((tokId, score)) = self.nodes[cur].entry {
                            foundAny = true
                            let cand = bestScore[pos] + score
                            if cand > bestScore[scan] {
                                bestScore[scan] = cand
                                bestPrev[scan] = pos
                                bestId[scan] = tokId
                                usedByteFallback[scan] = false
                            }
                        }
                    }
                    None => break
                }
            }

            // Fallback when no token covers this single character (or always allow unk/byte step)
            if !foundAny || bestScore[nextChar] <= negInf / 2.0 {
                let cand = bestScore[pos] + self.unkScore
                if cand > bestScore[nextChar] {
                    bestScore[nextChar] = cand
                    bestPrev[nextChar] = pos
                    bestId[nextChar] = self.unkId
                    usedByteFallback[nextChar] = self.byteFallback
                }
            }

            pos = nextChar
        }

        // Backtrack from n -> 0
        var spans: Vec<(uint, uint, uint32, bool)> = Vec.new()
        var cur = n
        while cur > 0 {
            let prev = bestPrev[cur]
            spans.push((prev, cur, bestId[cur], usedByteFallback[cur]))
            cur = prev
        }

        // Emit in forward order, expanding byteFallback or fusing consecutive <unk>
        var out: Vec<uint32> = Vec.withCapacity(spans.len())
        var lastUnk = false
        var idx = spans.len()
        while idx > 0 {
            idx -= 1
            let (s, e, id, isFb) = spans[idx]
            if isFb {
                var allMapped = true
                var bi = s
                while bi < e {
                    if self.byteFallbackIds[bytes[bi] as uint].isNone() {
                        allMapped = false
                        break
                    }
                    bi += 1
                }
                if allMapped {
                    bi = s
                    while bi < e {
                        out.push(self.byteFallbackIds[bytes[bi] as uint].unwrap())
                        bi += 1
                    }
                    lastUnk = false
                    continue
                }
            }
            if id == self.unkId {
                if !lastUnk {
                    out.push(self.unkId)
                }
                lastUnk = true
            } else {
                out.push(id)
                lastUnk = false
            }
        }
        out
    }
}

func findUnigramEdge(node: &UnigramTrieNode, b: uint8) -> Option<uint> {
    let edges = node.edges.asSlice()
    var lo: uint = 0
    var hi = edges.len()
    while lo < hi {
        let mid = (lo + hi) / 2
        let eb = edges[mid].0
        if eb < b {
            lo = mid + 1
        } else if eb > b {
            hi = mid
        } else {
            return Some(edges[mid].1)
        }
    }
    None
}

func insertUnigramPiece(nodes: &mut Vec<UnigramTrieNode>, bytes: &[uint8], id: uint32, score: float64) {
    var cur: uint = 0
    var i: uint = 0
    while i < bytes.len() {
        let b = bytes[i]
        match findUnigramEdge(&nodes[cur], b) {
            Some(nxt) => { cur = nxt }
            None => {
                let nxt = nodes.len()
                nodes.push(UnigramTrieNode { edges: Vec.new(), entry: None })
                var pos: uint = 0
                while pos < nodes[cur].edges.len() && nodes[cur].edges[pos].0 < b {
                    pos += 1
                }
                nodes[cur].edges.insert(pos, (b, nxt))
                cur = nxt
            }
        }
        i += 1
    }
    if nodes[cur].entry.isNone() {
        nodes[cur].entry = Some((id, score))
    }
}
