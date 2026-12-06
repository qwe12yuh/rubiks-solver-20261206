// Two-phase HTM search in three axis frames and both directions.
// Short premoves expose solutions whose subgroup run lies inside the move sequence.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const CORNERS = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGES = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const CORNER_STICKERS = [[8,9,20],[6,18,38],[0,36,47],[2,45,11],[29,26,15],[27,44,24],[33,53,42],[35,17,51]];
const EDGE_STICKERS = [[5,10],[7,19],[3,37],[1,46],[32,16],[28,25],[30,43],[34,52],[23,12],[21,41],[50,39],[48,14]];
const TWISTS = 2187;
const FLIPS = 2048;
const PERMS = 40320;
const ALL_MOVES = Array.from({length: 18}, (_, m) => m);
const G1_MOVES = [0,1,2,4,7,9,10,11,13,16];
const INV_MOVE = Uint8Array.from(ALL_MOVES, m => m + 2 - 2 * (m % 3));
const FACE = Uint8Array.from(ALL_MOVES, m => m / 3 | 0);
const FACT = [1,1,2,6,24,120,720,5040,40320];
const POP = new Uint8Array(4096);
for (let i = 1; i < POP.length; i++) POP[i] = POP[i >> 1] + (i & 1);

const identity = (n) => Uint8Array.from({length: n}, (_, i) => i);
const makeCube = () => ({ cp: identity(8), co: new Uint8Array(8), ep: identity(12), eo: new Uint8Array(12) });

function parseCube(s) {
  const c = makeCube();
  for (const [pieces, stickers, perm, ori] of [[CORNERS,CORNER_STICKERS,c.cp,c.co],[EDGES,EDGE_STICKERS,c.ep,c.eo]]) {
    for (let p = 0; p < pieces.length; p++) {
      const colors = stickers[p].map(i => s[i]).join('');
      for (let o = 0; o < colors.length; o++) {
        const k = pieces.indexOf(colors.slice(o) + colors.slice(0, o));
        if (k >= 0) {
          perm[p] = k;
          ori[p] = o;
          break;
        }
      }
    }
  }
  return c;
}

function multiply(a, b) {
  const c = makeCube();
  for (let p = 0; p < 8; p++) {
    c.cp[p] = a.cp[b.cp[p]];
    c.co[p] = (a.co[b.cp[p]] + b.co[p]) % 3;
  }
  for (let p = 0; p < 12; p++) {
    c.ep[p] = a.ep[b.ep[p]];
    c.eo[p] = a.eo[b.ep[p]] ^ b.eo[p];
  }
  return c;
}

function inverse(c) {
  const b = makeCube();
  for (let p = 0; p < 8; p++) {
    b.cp[c.cp[p]] = p;
    b.co[c.cp[p]] = (3 - c.co[p]) % 3;
  }
  for (let p = 0; p < 12; p++) {
    b.ep[c.ep[p]] = p;
    b.eo[c.ep[p]] = c.eo[p];
  }
  return b;
}

function pieceMap(pieces, faces) {
  const pos = new Uint8Array(pieces.length);
  const shift = new Uint8Array(pieces.length);
  for (let i = 0; i < pieces.length; i++) {
    const colors = Array.from(pieces[i], c => FACES[faces[FACES.indexOf(c)]]);
    pos[i] = pieces.findIndex(p => colors.every(color => p.includes(color)));
    shift[i] = pieces[pos[i]].indexOf(colors[0]);
  }
  return { pos, shift };
}

function symmetry(faces, sign) {
  const move = Uint8Array.from(ALL_MOVES, m => 3 * faces[FACE[m]] + (sign === 1 ? m % 3 : 2 - m % 3));
  const inv = new Uint8Array(18);
  for (let m = 0; m < 18; m++) inv[move[m]] = m;
  return { faces, sign, move, inv, c: pieceMap(CORNERS, faces), e: pieceMap(EDGES, faces) };
}

const AXIS_ORDERS = [[0,1,2],[0,2,1],[2,0,1],[2,1,0],[1,2,0],[1,0,2]];
const SYM = [];
for (let a = 0; a < 6; a++) {
  for (let b = 0; b < 8; b++) {
    const faces = AXIS_ORDERS[a].map((f, i) => f + ((b >> i & 1) * 3));
    faces.push(...faces.map(f => (f + 3) % 6));
    SYM.push(symmetry(faces, (a + POP[b]) % 2 ? -1 : 1));
  }
}
const SYM16 = SYM.slice(0, 16);
const AXES = [SYM[0], SYM[16], SYM[32]];

function conjugate(c, s) {
  const b = makeCube();
  for (let p = 0; p < 8; p++) {
    const k = c.cp[p], d = s.c.pos[p];
    b.cp[d] = s.c.pos[k];
    b.co[d] = (6 + s.sign * c.co[p] + s.c.shift[p] - s.c.shift[k]) % 3;
  }
  for (let p = 0; p < 12; p++) {
    const k = c.ep[p], d = s.e.pos[p];
    b.ep[d] = s.e.pos[k];
    b.eo[d] = c.eo[p] ^ s.e.shift[p] ^ s.e.shift[k];
  }
  return b;
}

// Axis normals are ordered so the cross product of (U,R) is -F.
const NORMALS = [[0,1,0],[1,0,0],[0,0,1],[0,-1,0],[-1,0,0],[0,0,-1]];
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const [x,y,z] = NORMALS[f];
  const faces = NORMALS.map(([a,b,c], j) => {
    if (j % 3 === f % 3) return j;
    return NORMALS.findIndex(([u,v,w]) => u === z*b-y*c && v === x*c-z*a && w === y*a-x*b);
  });
  const p = pieceMap(CORNERS, faces), q = pieceMap(EDGES, faces);
  const c = makeCube();
  for (let i = 0; i < 8; i++) {
    if (!CORNERS[i].includes(FACES[f])) continue;
    c.cp[p.pos[i]] = i;
    c.co[p.pos[i]] = p.shift[i];
  }
  for (let i = 0; i < 12; i++) {
    if (!EDGES[i].includes(FACES[f])) continue;
    c.ep[q.pos[i]] = i;
    c.eo[q.pos[i]] = q.shift[i];
  }
  const d = multiply(c, c);
  MOVES.push(c, d, multiply(d, c));
}

function rank(a, start = 0, n = a.length, base = 0) {
  let r = 0, used = 0;
  for (let i = 0; i < n; i++) {
    const p = a[start + i] - base;
    const bit = 1 << p;
    r = r * (n - i) + p - POP[used & (bit - 1)];
    used |= bit;
  }
  return r;
}

function unrank(r, a) {
  let avail = (1 << a.length) - 1;
  for (let i = 0; i < a.length; i++) {
    const f = FACT[a.length - 1 - i];
    let d = r / f | 0;
    r %= f;
    let bit = avail & -avail;
    for (let left = avail; d > 0; d--) {
      left ^= bit;
      bit = left & -left;
    }
    avail ^= bit;
    a[i] = 31 - Math.clz32(bit);
  }
}

function encodeOri(a, base) {
  let n = 0;
  for (let i = 0; i < a.length - 1; i++) n = n * base + a[i];
  return n;
}

function decodeOri(n, a, base) {
  let sum = 0;
  for (let i = a.length - 2; i >= 0; i--) {
    const d = n % base;
    a[i] = d;
    sum += d;
    n = n / base | 0;
  }
  a[a.length - 1] = (base - sum % base) % base;
}

function combinations(n, goal) {
  const masks = [goal];
  const index = new Uint16Array(1 << n);
  for (let b = 0; b < index.length; b++) {
    if (b !== goal && POP[b] === 4) {
      index[b] = masks.length;
      masks.push(b);
    }
  }
  return { masks, index };
}

const SLICE = combinations(12, 0xf00);
const COMB = combinations(8, 0x0f);
function permuteMask(mask, p) {
  let r = 0;
  for (let i = 0; i < p.length; i++) r |= (mask >> p[i] & 1) << i;
  return r;
}
function forwardMask(mask, p) {
  let r = 0;
  for (let i = 0; i < p.length; i++) r |= (mask >> i & 1) << p[i];
  return r;
}
function pieceMask(p, lo) {
  let r = 0;
  for (let i = 0; i < p.length; i++) r |= (p[i] >= lo ? 1 : 0) << i;
  return r;
}

function oriTables(size, n, base, key) {
  const out = new Uint16Array(size * 18), a = new Uint8Array(n), b = new Uint8Array(n);
  const p = key + 'p', o = key + 'o';
  for (let i = 0; i < size; i++) {
    decodeOri(i, a, base);
    for (let m = 0; m < 18; m++) {
      const move = MOVES[m];
      for (let j = 0; j < n; j++) b[j] = (a[move[p][j]] + move[o][j]) % base;
      out[i * 18 + m] = encodeOri(b, base);
    }
  }
  return out;
}

function permTables(n, key, start, moves) {
  const out = new Uint16Array(FACT[n] * moves.length), a = new Uint8Array(n), b = new Uint8Array(n);
  for (let i = 0; i < FACT[n]; i++) {
    unrank(i, a);
    for (let m = 0; m < moves.length; m++) {
      const p = MOVES[moves[m]][key];
      for (let j = 0; j < n; j++) b[j] = a[p[start + j] - start];
      out[i * moves.length + m] = rank(b);
    }
  }
  return out;
}

function permAction(syms, key, start, n) {
  const a = new Uint8Array(n), b = new Uint8Array(n);
  const out = new Uint16Array(syms.length * FACT[n]);
  for (let i = 0; i < FACT[n]; i++) {
    unrank(i, a);
    for (let s = 0; s < syms.length; s++) {
      const p = syms[s][key].pos;
      for (let j = 0; j < n; j++) b[p[start + j] - start] = p[start + a[j]] - start;
      out[s * FACT[n] + i] = rank(b);
    }
  }
  return out;
}

function oriAction(syms, key, n, base, size) {
  const a = new Uint8Array(n), b = new Uint8Array(n);
  const out = new Uint16Array(syms.length * size);
  for (let i = 0; i < size; i++) {
    decodeOri(i, a, base);
    for (let s = 0; s < syms.length; s++) {
      const { sign } = syms[s], p = syms[s][key].pos;
      for (let j = 0; j < n; j++) b[p[j]] = (base + sign * a[j]) % base;
      out[s * size + i] = encodeOri(b, base);
    }
  }
  return out;
}

function orbit(size, syms, apply) {
  const meta = new Int32Array(size).fill(-1), reps = [], stabilizers = [];
  const inv = syms.map(s => syms.findIndex(t => s.faces.every((f, i) => t.faces[f] === i)));
  for (let a = 0; a < size; a++) {
    if (meta[a] !== -1) continue;
    const id = reps.length;
    const fixed = [];
    reps.push(a);
    for (let s = 0; s < syms.length; s++) {
      const b = apply(a, s);
      if (b === a && s !== 0) fixed.push(s);
      if (meta[b] === -1) meta[b] = id * syms.length + inv[s];
    }
    stabilizers.push(fixed);
  }
  return { meta, reps, stabilizers, order: syms.length };
}

function nibble(dist) {
  const packed = new Uint8Array(Math.ceil(dist.length / 2));
  for (let i = 0; i < dist.length; i += 2) packed[i >> 1] = dist[i] | (dist[i + 1] << 4);
  return packed;
}

function distance(i, table) {
  return table[i >> 1] >> ((i & 1) * 4) & 15;
}

function smallProduct(orbits, movesA, movesB, n, conjugateB, count) {
  const { meta, reps, stabilizers, order } = orbits;
  const dist = new Uint8Array(reps.length * n).fill(255);
  const queue = new Uint32Array(dist.length);
  dist[0] = 0;
  let end = 1;
  for (let i = 0; i < end; i++) {
    const idx = queue[i], a = idx / n | 0, b = idx - a * n;
    const depth = dist[idx] + 1;
    for (let m = 0; m < count; m++) {
      const raw = movesA[reps[a] * count + m], k = meta[raw];
      const row = k / order | 0, s = k % order;
      const v = conjugateB(movesB[b * count + m], s, raw);
      const base = row * n, j = base + v;
      if (dist[j] !== 255) continue;
      dist[j] = depth;
      queue[end++] = j;
      for (const f of stabilizers[row]) {
        const alias = base + conjugateB(v, f, reps[row]);
        if (dist[alias] !== 255) continue;
        dist[alias] = depth;
        queue[end++] = alias;
      }
    }
  }
  if (end !== dist.length) throw Error('disconnected pruning table');
  return nibble(dist);
}

const tm = oriTables(TWISTS, 8, 3, 'c');
const fm = oriTables(FLIPS, 12, 2, 'e');
const sm = Uint16Array.from({length: 495 * 18}, (_, i) => SLICE.index[permuteMask(SLICE.masks[i / 18 | 0], MOVES[i % 18].ep)]);
const t16 = oriAction(SYM16, 'c', 8, 3, TWISTS);

function buildPhaseTwoTables() {
  const ec = permTables(8, 'ep', 0, G1_MOVES);
  const cc = permTables(8, 'cp', 0, G1_MOVES);
  const mc = permTables(4, 'ep', 8, G1_MOVES);
  const combMoves = new Uint8Array(1400);
  const cornerComb = new Uint8Array(PERMS);
  const p = new Uint8Array(8);
  for (let i = 0; i < PERMS; i++) {
    unrank(i, p);
    let parity = 0, seen = 0;
    for (let j = 0; j < 8; j++) {
      parity ^= (p[j] - POP[seen & ((1 << p[j]) - 1)]) & 1;
      seen |= 1 << p[j];
    }
    cornerComb[i] = COMB.index[255 ^ pieceMask(p, 4)] * 2 + parity;
  }
  for (let i = 0; i < 140; i++) {
    for (let m = 0; m < 10; m++) {
      const move = G1_MOVES[m];
      combMoves[i * 10 + m] = 2 * COMB.index[permuteMask(COMB.masks[i >> 1], MOVES[move].cp)]
        + ((i & 1) ^ (move % 3 === 1 ? 0 : 1));
    }
  }

  const e16 = permAction(SYM16, 'e', 0, 8);
  const c16 = permAction(SYM16, 'c', 0, 8);
  const m16 = permAction(SYM16, 'e', 8, 4);
  const cOrbit = orbit(PERMS, SYM16, (a, s) => c16[s * PERMS + a]);
  const eOrbit = orbit(PERMS, SYM16, (a, s) => e16[s * PERMS + a]);
  const combSym = Uint8Array.from({length: 16 * 140}, (_, i) => {
    const s = SYM16[i / 140 | 0], b = COMB.masks[(i % 140) >> 1];
    return 2 * COMB.index[forwardMask(s.faces[0] === 0 ? b : 255 ^ b, s.c.pos)] + (i & 1);
  });
  const mAct = (b, s) => m16[s * 24 + b];
  const cAct = (b, s) => combSym[s * 140 + b];
  const smallCM = smallProduct(cOrbit, cc, mc, 24, mAct, 10);
  const smallEM = smallProduct(eOrbit, ec, mc, 24, mAct, 10);
  const smallEB = smallProduct(eOrbit, ec, combMoves, 140, cAct, 10);
  const cm = new Uint8Array(PERMS * 24), em = new Uint8Array(PERMS * 24), eb = new Uint8Array(PERMS * 140);
  for (let p = 0; p < PERMS; p++) {
    const v = cOrbit.meta[p], w = eOrbit.meta[p];
    const cr = (v >> 4) * 24, er = (w >> 4) * 24, br = (w >> 4) * 140;
    const cs = (v & 15) * 24, es = (w & 15) * 24, bs = (w & 15) * 140;
    for (let s = 0; s < 24; s++) {
      cm[p * 24 + s] = distance(cr + m16[cs + s], smallCM);
      em[p * 24 + s] = distance(er + m16[es + s], smallEM);
    }
    for (let s = 0; s < 140; s++) eb[p * 140 + s] = distance(br + combSym[bs + s], smallEB);
  }
  return {cc, ec, mc, cm, em, eb, cornerComb};
}

function buildCorners() {
  const c48 = permAction(SYM, 'c', 0, 8);
  const coSym = oriAction(SYM, 'c', 8, 3, TWISTS);
  const o = orbit(PERMS, SYM, (a,s) => c48[s * PERMS + a]);
  const cpMove = permTables(8, 'cp', 0, ALL_MOVES);
  const p = new Uint8Array(8), t = new Uint8Array(8);
  const add = new Uint16Array(TWISTS * TWISTS);
  const digits = Array.from({length: TWISTS}, (_, i) => {
    const d = new Uint8Array(8);
    decodeOri(i, d, 3);
    return d;
  });
  for (let a = 0; a < TWISTS; a++) {
    const x = digits[a];
    for (let b = 0; b < TWISTS; b++) {
      const y = digits[b];
      let v = 0;
      for (let i = 0; i < 7; i++) v = 3 * v + (x[i] + y[i]) % 3;
      add[a * TWISTS + b] = v;
    }
  }
  const offsets = new Uint16Array(PERMS * 48);
  for (let a = 0; a < PERMS; a++) {
    unrank(a, p);
    for (let s = 8; s < 48; s++) {
      const {pos, shift} = SYM[s].c;
      for (let j = 0; j < 8; j++) t[pos[j]] = (3 + shift[j] - shift[p[j]]) % 3;
      offsets[a * 48 + s] = encodeOri(t, 3);
    }
  }
  const table = smallProduct(o, cpMove, tm, TWISTS, (b,s,a) => add[offsets[a * 48 + s] * TWISTS + coSym[s * TWISTS + b]], 18);
  const cpRow = new Int32Array(PERMS), cpS = new Int32Array(PERMS), cpOff = new Int32Array(PERMS);
  for (let a = 0; a < PERMS; a++) {
    const k = o.meta[a], s = k % 48;
    cpRow[a] = (k / 48 | 0) * TWISTS;
    cpS[a] = s * TWISTS;
    cpOff[a] = offsets[a * 48 + s] * TWISTS;
  }
  return { table, cpMove, add, coSym, cpRow, cpS, cpOff };
}

function makeFlipSlice() {
  const f16 = oriAction(SYM16, 'e', 12, 2, FLIPS);
  const maskMap = new Int32Array(16 * 495), delta = new Uint16Array(16 * 495);
  for (let s = 0; s < 16; s++) {
    const {pos, shift} = SYM16[s].e;
    for (let a = 0; a < 495; a++) {
      const mask = SLICE.masks[a];
      let v = 0;
      for (let p = 0; p < 12; p++) {
        if (pos[p] === 11) continue;
        v |= (shift[p] ^ (shift[mask >> p & 1 ? 8 : 0])) << (10 - pos[p]);
      }
      maskMap[s * 495 + a] = SLICE.index[forwardMask(mask, pos)] << 11;
      delta[s * 495 + a] = v;
    }
  }
  // Canonicalize edge flips and middle-edge placement under the 16 axis symmetries.
  const o = orbit(495 * FLIPS, SYM16, (i,s) => {
    const k = s * 495 + (i >> 11);
    return maskMap[k] | (f16[s * FLIPS + (i & 2047)] ^ delta[k]);
  });
  const nextBase = new Int32Array(o.reps.length * 18);
  const nextSym = new Int32Array(o.reps.length * 18);
  for (let a = 0; a < o.reps.length; a++) {
    const raw = o.reps[a];
    for (let m = 0; m < 18; m++) {
      const k = o.meta[(sm[(raw >> 11) * 18 + m] << 11) | fm[(raw & 2047) * 18 + m]];
      nextBase[a * 18 + m] = (k >> 4) * TWISTS;
      nextSym[a * 18 + m] = (k & 15) * TWISTS;
    }
  }
  return { ...o, nextBase, nextSym };
}

function buildDirect(depth) {
  const {meta,reps,stabilizers,nextBase,nextSym} = makeFlipSlice();
  const table = new Uint8Array(Math.ceil(reps.length*TWISTS/2));
  table[0] = 1;
  const twistNext = new Uint16Array(tm.length*16);
  for (let j=0;j<tm.length;j++) {
    for (let s=0;s<16;s++) twistNext[j*16+s] = t16[s*TWISTS+tm[j]];
  }
  const step = Uint32Array.from(nextBase,(b,i) => (b/TWISTS|0)*16 + (nextSym[i]/TWISTS|0));
  let current = [new Uint32Array(1 << 18)], size = 1;
  // Zero encodes an unvisited state. The exact eighth layer bounds all remaining states.
  for (let d=1;d<=depth;d++) {
    let count=0;
    const keep=d<depth;
    const next=[];
    const append=(idx) => {
      if (keep) {
        if ((count&262143)===0) next.push(new Uint32Array(262144));
        next[count>>18][count&262143]=idx;
      }
      count++;
    };
    for (let j=0;j<size;j++) {
      const idx=current[j>>18][j&262143], a=idx/TWISTS|0, t=idx-a*TWISTS;
      const off=a*18, tc=t*288;
      for (let m=0;m<18;m++) {
        const code=step[off+m], row=code>>4, base=row*TWISTS, to=twistNext[tc+m*16+(code&15)];
        const k=base+to, shift=(k&1)*4;
        if ((table[k>>1]>>shift&15)!==0) continue;
        table[k>>1]|=(d+1)<<shift;
        append(k);
        const fixed=stabilizers[row];
        for (let s=0;s<fixed.length;s++) {
          const v=base+t16[fixed[s]*TWISTS+to], bit=(v&1)*4;
          if ((table[v>>1]>>bit&15)!==0) continue;
          table[v>>1]|=(d+1)<<bit;
          append(v);
        }
      }
    }
    current=next;
    size=count;
  }
  const row = new Int32Array(meta.length), sym = new Uint16Array(meta.length);
  for (let i=0;i<meta.length;i++) {
    row[i]=(meta[i]>>4)*TWISTS;
    sym[i]=(meta[i]&15)*TWISTS;
  }
  return { table, row, sym, cap: depth + 1 };
}

const NEXT_MOVES = Array.from({length: 7}, (_, f) => Uint8Array.from(ALL_MOVES.filter(m => FACE[m] !== f && FACE[m] + 3 !== f)));
const NEXT_G1 = Array.from({length: 7}, (_, f) => Uint8Array.from(G1_MOVES.map((_, i) => i).filter(i => FACE[G1_MOVES[i]] !== f && FACE[G1_MOVES[i]] + 3 !== f)));
const IN_G1 = Uint8Array.from(ALL_MOVES, m => +G1_MOVES.includes(m));

function simplify(moves) {
  const out = [];
  for (const move of moves) {
    const m = out[out.length - 1];
    if (FACE[move] === FACE[m]) {
      out.pop();
      const k = (move % 3 + m % 3 + 2) % 4;
      if (k !== 0) out.push(FACE[m] * 3 + k - 1);
    } else {
      out.push(move);
    }
  }
  return out;
}

function oriented(c) {
  return [encodeOri(c.co, 3), encodeOri(c.eo, 2), SLICE.index[pieceMask(c.ep, 8)]];
}

function sortedSliceTables() {
  const out = new Uint16Array(495 * 24 * 18);
  const p = new Uint8Array(4), q = new Uint8Array(4), a = new Uint8Array(12);
  for (let k = 0; k < 495; k++) {
    for (let r = 0; r < 24; r++) {
      unrank(r, p);
      let i = 0;
      for (let j = 0; j < 12; j++) if ((SLICE.masks[k] >> j & 1) !== 0) a[j] = p[i++];
      for (let m = 0; m < 18; m++) {
        const slice = sm[k * 18 + m], mask = SLICE.masks[slice], perm = MOVES[m].ep;
        let n = 0;
        for (let j = 0; j < 12; j++) if ((mask >> j & 1) !== 0) q[n++] = a[perm[j]];
        out[(k * 24 + r) * 18 + m] = 24 * slice + rank(q);
      }
    }
  }
  return out;
}

function buildTwoPhase(giant, cornersDb) {
  const {cm, em, eb, cc, ec, mc, cornerComb} = buildPhaseTwoTables();
  const p1 = new Uint8Array(32), p2 = new Uint8Array(32);
  const {cpMove, cpRow, add, cpOff, coSym, cpS, table} = cornersDb;
  const sm4 = sortedSliceTables();
  const edgeStack = new Uint8Array(33 * 12);
  const q4 = new Uint8Array(4);
  let edgeReady = 0;
  let nodes, probes, phase2Nodes, maxNodes, maxProbes;
  let stopAt, result, best, start, split, tail, stop, first;
  function checkCorner(p,t) {
    return distance(cpRow[p] + add[cpOff[p] + coSym[cpS[p] + t]], table);
  }
  function h1(t,f,s) {
    const x = (s << 11) | f;
    const idx = giant.row[x] + t16[giant.sym[x] + t];
    const code = distance(idx, giant.table);
    return code ? code - 1 : giant.cap;
  }
  function h2(c,e,s) {
    return Math.max(cm[c * 24 + s], em[e * 24 + s], eb[e * 140 + cornerComb[c]]);
  }
  function dfs2(c, e, s, left, pos, face) {
    if (++phase2Nodes + nodes >= maxNodes && !first) {
      stop = true;
      return false;
    }
    if ((c | e | s) === 0) {
      tail = pos;
      return true;
    }
    const moves = NEXT_G1[face], ci = c * 10, ei = e * 10, si = s * 10;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i], a = cc[ci + m], b = ec[ei + m], d = mc[si + m];
      if (h2(a, b, d) >= left) continue;
      p2[pos] = G1_MOVES[m];
      if (dfs2(a,b,d,left - 1,pos + 1,FACE[G1_MOVES[m]])) return true;
      if (stop) return false;
    }
    return false;
  }
  function probe(face,c,s) {
    const take = Math.min(18, best - split - start.pre.length - 1, first ? 18 : 13);
    if (take < 0) return;
    probes++;
    if (cm[c*24+s] > take) return;
    // Reconstruct the edge permutation only for probes that pass the corner bound.
    for (let i = edgeReady; i < split; i++) {
      const ep = MOVES[p1[i]].ep, off = i * 12;
      for (let j = 0; j < 12; j++) edgeStack[off + 12 + j] = edgeStack[off + ep[j]];
    }
    edgeReady = split;
    const e = rank(edgeStack, split * 12, 8);
    for (let left = h2(c, e, s); left <= take; left++) {
      if (!dfs2(c,e,s,left,0,face)) {
        if (stop) return;
        continue;
      }
      const seq = simplify([...p1.subarray(0,split), ...p2.subarray(0,tail), ...start.pre]);
      if (seq.length < best) {
        best = seq.length;
        const ans = seq.map(m => start.axis.inv[m]);
        result = start.inv ? ans.reverse().map(m => INV_MOVE[m]) : ans;
        first = false;
      }
      if (best <= stopAt) stop = true;
      break;
    }
  }
  function dfs1(t,f,s,p,left,pos,face) {
    if (++nodes + phase2Nodes >= maxNodes || probes >= maxProbes) {
      stop = true;
      return;
    }
    if (left === 0) {
      if ((t | f | (s / 24 | 0)) === 0) probe(face,p,s);
      return;
    }
    const moves = NEXT_MOVES[face], ti = t * 18, fi = f * 18, si = s * 18, pi = p * 18;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      if (left === 1 && IN_G1[m]) continue;
      const a = tm[ti + m], b = fm[fi + m], d = sm4[si + m];
      const h = h1(a,b,d / 24 | 0);
      if (h >= left) {
        if (h > left && m % 3 === 0 && moves[i + 1] === m + 1) i += 2;
        continue;
      }
      const nextCP = cpMove[pi + m], remain = best - start.pre.length - pos - 2;
      if (remain < 11 && checkCorner(nextCP,a) > remain) continue;
      p1[pos] = m;
      if (edgeReady > pos) edgeReady = pos;
      dfs1(a,b,d,nextCP,left - 1,pos + 1,FACE[m]);
      if (stop || split + start.pre.length >= best) return;
    }
  }
  function dfs1Any(t,f,s,p,left,pos,face,lastInG1) {
    if (++nodes+phase2Nodes>=maxNodes || probes>=maxProbes) {
      stop=true;
      return;
    }
    if (!lastInG1 && (t|f|(s/24|0))===0) {
      split=pos;
      probe(face,p,s);
      if (stop) return;
    }
    if (left===0 || pos+1+start.pre.length>=best) return;
    const moves=NEXT_MOVES[face], ti=t*18, fi=f*18, si=s*18, pi=p*18;
    for (let i=0;i<moves.length;i++) {
      const m=moves[i];
      if (left===1 && IN_G1[m]) continue;
      const a=tm[ti+m], b=fm[fi+m], d=sm4[si+m];
      const h=h1(a,b,d/24|0);
      if (h>=left) {
        if (h>left && m%3===0 && moves[i+1]===m+1) i+=2;
        continue;
      }
      const nextCP=cpMove[pi+m], remain=best-start.pre.length-pos-2;
      if (remain<11 && checkCorner(nextCP,a)>remain) continue;
      p1[pos]=m;
      if (edgeReady>pos) edgeReady=pos;
      dfs1Any(a,b,d,nextCP,left-1,pos+1,FACE[m],IN_G1[m]);
      if (stop || pos+1+start.pre.length>=best) return;
    }
  }
  function makeRoots(c, preMax) {
    const ci = inverse(c), sets = [[], []];
    for (const axis of AXES) {
      for (let inv = 0; inv < 2; inv++) {
        const rot = conjugate(inv ? ci : c, axis);
        const push = (cube, pre) => {
          const [t,f,s] = oriented(cube);
          let n = 0;
          for (const e of cube.ep) if (e >= 8) q4[n++] = e - 8;
          sets[pre.length].push({c:cube,t,f,s:s * 24 + rank(q4),p:rank(cube.cp),lb:h1(t,f,s),axis,inv,pre});
        };
        push(rot, []);
        if (preMax < 1) continue;
        for (let m = 0; m < 18; m++) {
          if (IN_G1[m]) continue;
          const x = multiply(MOVES[m], rot);
          push(x, [m]);
        }
      }
    }
    for (const set of sets) set.sort((a,b) => a.lb - b.lb);
    return sets;
  }
  // Prepending a turn relabels each positioned piece. These stacks hold that relabelling.
  const leftCP = new Uint8Array(18*32);
  const leftEP = new Uint8Array(18*24);
  const preCorner = new Uint8Array(8*8), preEdge = new Uint8Array(8*12);
  const preRank = new Uint8Array(8);
  const preMoves = Array.from({length:7},(_,f) => Uint8Array.from(ALL_MOVES.filter(m => FACE[m] !== f && FACE[m] !== f+3)));
  const preState = { c:makeCube(), axis:AXES[0], inv:0, pre:[] };
  for (let m=0;m<18;m++) {
    const a=MOVES[m];
    for (let p=0;p<8;p++) {
      for (let o=0;o<3;o++) leftCP[m*32+p*4+o]=a.cp[p]*4+(a.co[p]+o)%3;
    }
    for (let p=0;p<12;p++) {
      for (let o=0;o<2;o++) leftEP[m*24+p*2+o]=a.ep[p]*2+(a.eo[p]^o);
    }
  }
  let preLength, costLimit;
  function preDfs(level, face) {
    const moves = preMoves[face], c = level*8, e = level*12;
    const last = level+1===preLength;
    for (let k=0;k<moves.length;k++) {
      if (stop) return;
      const m=moves[k];
      if (last && IN_G1[m]) continue;
      if (++nodes + phase2Nodes >= maxNodes || probes >= maxProbes) {
        stop=true;
        return;
      }
      const cm=m*32, em=m*24;
      preState.pre[preLength-level-1]=m;
      if (!last) {
        for (let j=0;j<8;j++) preCorner[c+8+j]=leftCP[cm+preCorner[c+j]];
        for (let j=0;j<12;j++) preEdge[e+12+j]=leftEP[em+preEdge[e+j]];
        preDfs(level+1,FACE[m]);
        continue;
      }
      let t=0, f=0, mask=0, n=0;
      for (let j=0;j<7;j++) t=t*3+(leftCP[cm+preCorner[c+j]]&3);
      for (let j=0;j<12;j++) {
        const x=leftEP[em+preEdge[e+j]], p=x>>1;
        preState.c.ep[j]=p;
        if (j<11) f=f*2+(x&1);
        if (p>=8) {
          mask|=1<<j;
          q4[n++]=p-8;
        }
      }
      const s=SLICE.index[mask], len=costLimit-preLength, lb=h1(t,f,s);
      if (lb>len || preLength+lb>=best) continue;
      for (let j=0;j<8;j++) preRank[j]=leftCP[cm+preCorner[c+j]]>>2;
      const p=rank(preRank), sorted=s*24+rank(q4);
      start=preState;
      edgeReady=0;
      edgeStack.set(preState.c.ep);
      dfs1Any(t,f,sorted,p,len,0,6,0);
    }
  }
  function deepPre(c,prior,goal,nodeLimit,probeLimit,stages) {
    maxNodes=nodeLimit;
    maxProbes=probeLimit;
    nodes=probes=phase2Nodes=0;
    stopAt=goal;
    best=prior.length;
    result=prior;
    first=false;
    stop=false;
    const ci=inverse(c);
    const roots=[];
    for (const axis of AXES) {
      roots.push({axis,inv:0,c:conjugate(c,axis)}, {axis,inv:1,c:conjugate(ci,axis)});
    }
    for (const [p,cost,quota] of stages) {
      if (stop) break;
      preLength=p;
      costLimit=cost;
      preState.pre.length=p;
      const allowance = quota === undefined ? nodeLimit : Math.ceil(quota/6);
      for (const root of roots) {
        if (stop) break;
        maxNodes=Math.min(nodeLimit,nodes+phase2Nodes+allowance);
        preState.axis=root.axis;
        preState.inv=root.inv;
        for (let j=0;j<8;j++) preCorner[j]=root.c.cp[j]*4+root.c.co[j];
        for (let j=0;j<12;j++) preEdge[j]=root.c.ep[j]*2+root.c.eo[j];
        preDfs(0,6);
        if (best>goal && nodes+phase2Nodes<nodeLimit && probes<maxProbes) stop=false;
      }
    }
    return {moves:result,nodes,probes,phase2Nodes};
  }
  function solveTwo(c, prior, goal, nodeLimit, probeLimit, preMax, maxDepth = 17) {
    nodes = probes = phase2Nodes = 0;
    maxNodes = nodeLimit;
    maxProbes = probeLimit;
    stopAt = goal;
    best = prior?.length ?? 32;
    result = prior;
    first = !prior;
    stop = best <= goal;
    const sets = makeRoots(c, preMax);
    const layers = [];
    for (let p = 0; p <= preMax; p++) {
      for (const root of sets[p]) {
        for (let d = root.lb; d + p <= maxDepth; d++) {
          const cost = d + p, slack = d - root.lb;
          const priority = 4 * slack + 2 * cost + 2 * p;
          layers.push({root,d,cost,priority});
        }
      }
    }
    layers.sort((a,b) => a.priority-b.priority);
    for (const layer of layers) {
      if (stop) break;
      if (layer.cost >= best) continue;
      start = layer.root;
      split = layer.d;
      edgeStack.set(start.c.ep);
      edgeReady = 0;
      if (split === 0) probe(6,start.p,start.s);
      else dfs1(start.t,start.f,start.s,start.p,split,0,6);
    }
    return { moves:result,nodes,probes,phase2Nodes,stopped:stop };
  }
  solveTwo.deepPre=deepPre;
  return solveTwo;
}

function makeEntry() {
  const two = buildTwoPhase(buildDirect(8), buildCorners());
  return function solve(cubes) {
    const solutions = cubes.map(c => {
      const answer = two(c, null, 0, 750000, 1000000, 1);
      const moves = answer.moves ?? two(c, null, 31, 100000000, 10000000, 0).moves;
      if (!moves) throw Error('two-phase fallback failed');
      return moves;
    });
    for (let i = 0; i < cubes.length; i++) {
      solutions[i] = two.deepPre(cubes[i], solutions[i], 14, 3100000, 1000000, [[2, 11, 240000], [3, 11, 300000], [4, 12, 700000], [3, 12, 650000], [2, 12, 450000], [5, 12, 660000], [4, 13, 630000], [3, 13, 530000]]).moves;
    }
    return { solutions };
  };
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(inputDir).sort();
const cubes = ids.map(id => parseCube(readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim()));
const { solutions } = makeEntry()(cubes);
for (let i = 0; i < ids.length; i++) {
  const output = join(outputDir, ids[i]);
  mkdirSync(output, { recursive: true });
  const moves = solutions[i].map(m => FACES[FACE[m]] + ['', '2', "'"][m % 3]);
  writeFileSync(join(output, 'solution.txt'), moves.join(' ') + '\n');
}
