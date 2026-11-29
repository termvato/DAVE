from __future__ import annotations
import json
import os
import re
import threading
import time
_c = ('bolt', 'nut', 'washer')
_e = {'bolt': ('M16', 'M24', 'M30'), 'nut': ('M24', 'M30', 'M36'), 'washer': ('M33',)}
_i = ('smallest', 'largest', 'middle')
_j = ('nearest tray', 'farthest tray', 'nearest fixture', 'farthest fixture', 'nearest robot', 'farthest robot', 'leftmost', 'rightmost', 'all')
SEATS = ('tray', 'hole', 'pocket', 'on_bolt')
_a = os.environ.get('RC_LLM_DIR', '/weights/llm_parse')
_l = float(os.environ.get('RC_LLM_TIMEOUT', '20'))
_d = 200

def _3(v):
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in ('', 'none', 'null', 'any'):
        return None
    return v

def _7(v):
    if not isinstance(v, str):
        return v
    w = v.strip().lower()
    m = re.fullmatch('m\\s?(\\d+)(\\s*x\\s*\\d+)?', w)
    return 'M' + m.group(1) if m else _4(w) or v

def _5(v):
    if not isinstance(v, str):
        return v
    w = v.strip().lower().replace(' ', '_')
    return {'hex_pocket': 'pocket', 'hexagon': 'pocket', 'bore': 'hole', 'bin': 'tray', 'bolt': 'on_bolt'}.get(w, w)

def _6(v):
    if not isinstance(v, str):
        return v
    w = v.strip().lower().replace('_', ' ')
    w = re.sub('\\b(closest|nearer|closer|near)\\b', 'nearest', w)
    w = re.sub('\\b(furthest|further|farther|far)\\b', 'farthest', w)
    w = re.sub('\\b(to|from|the)\\b', '', w)
    w = re.sub('\\b(arm|base|robot base)\\b', 'robot', w)
    w = {'left': 'leftmost', 'right': 'rightmost', 'both': 'all', 'each': 'all', 'every': 'all'}.get(w.strip(), w)
    return ' '.join(w.split())
_h = ('then', 'first', 'after', 'before', 'finally', 'next', 'afterwards', 'afterward', 'followed', 'second', 'last', 'once', 'step', 'begin', 'start', 'finish', 'end', 'later', 'prior', 'until', 'subsequently', 'lastly', 'firstly', 'secondly', 'order', 'sequence', 'when', 'having', 'followed')

def _fb(obj, instruction: str | None=None) -> dict | None:
    if not isinstance(obj, dict) or not isinstance(obj.get('goals'), list) or (not isinstance(obj.get('ordered'), bool)):
        return None
    if not 1 <= len(obj['goals']) <= 4:
        return None
    _hb = set(re.findall('\\d+', instruction)) if instruction is not None else None
    _jb = set(re.findall('[a-z]+', instruction.lower())) if instruction is not None else None
    goals = []
    for g in obj['goals']:
        if not isinstance(g, dict) or set(g) - {'part_kind', 'size', 'selector', 'seat', 'seat_size'}:
            return None
        kind, size, sel = (g.get('part_kind'), _3(g.get('size')), _3(g.get('selector')))
        seat, _ib = (g.get('seat'), _3(g.get('seat_size')))
        size, _ib, seat, sel = (_7(size), _7(_ib), _5(seat), _6(sel))
        if kind not in _c or seat not in SEATS:
            return None
        if size is not None and size not in _e[kind] + _i:
            return None
        if sel is not None and sel not in _j:
            return None
        if _ib is not None and _ib not in _e['bolt'] + _i:
            return None
        if _hb is not None:
            for s in (size, _ib):
                if s and s.startswith('M') and (s[1:] not in _hb):
                    return None
        if kind == 'bolt':
            if seat == 'on_bolt':
                return None
            seat = 'tray' if seat == 'tray' else 'hole'
        elif kind == 'nut' and seat == 'hole':
            seat = 'pocket'
        elif kind == 'washer' and seat == 'pocket':
            seat = 'hole'
        if kind != 'washer' or seat == 'tray':
            _ib = None
        if _jb is not None and seat == 'on_bolt' and (not _jb & {'bolt', 'bolts', 'screw', 'screws', 'it'}):
            seat = 'hole'
        goals.append({'part_kind': kind, 'size': size, 'selector': sel, 'seat': seat, 'seat_size': _ib})
    ordered = bool(obj['ordered']) and len(goals) > 1
    if ordered and _jb is not None and (not _jb & set(_h)):
        ordered = False
    return {'goals': goals, 'ordered': ordered}
_u = {'bolt': 'bolt', 'bolts': 'bolt', 'screw': 'bolt', 'screws': 'bolt', 'nut': 'nut', 'nuts': 'nut', 'washer': 'washer', 'washers': 'washer'}
_v = ('bolts', 'nuts', 'washers', 'screws')
_z = ('tray', 'bin', 'box', 'container', 'dish')
_p = ('hole', 'holes', 'bore', 'bores', 'opening', 'openings', 'socket', 'sockets', 'slot', 'slots', 'fixture')
_w = ('pocket', 'pockets', 'hex', 'hexagonal', 'hexagon', 'hexagons', 'recess', 'recesses', 'cavity', 'nest', 'seat', 'seats')
_y = ('smaller', 'smallest', 'shorter', 'shortest', 'thinner', 'thinnest', 'little', 'littler', 'littlest', 'small', 'short', 'tiny', 'tiniest', 'narrower', 'narrowest')
_q = ('larger', 'largest', 'longer', 'longest', 'bigger', 'biggest', 'thicker', 'thickest', 'large', 'big', 'long', 'wider', 'widest')
_r = ('middle', 'medium', 'mid', 'intermediate', 'midsize', 'midsized')
_s = ('nearer', 'nearest', 'closer', 'closest')
_o = ('farther', 'further', 'farthest', 'furthest')
_m = ('both', 'two', 'three', 'all', 'each', 'every')
_t = ('then', 'first', 'after', 'before', 'finally', 'next', 'afterwards', 'followed', 'second', 'last', 'once', 'step')
_x = {'tray': 'tray', 'bin': 'tray', 'fixture': 'fixture', 'block': 'fixture', 'robot': 'robot', 'arm': 'robot'}

def _4(w):
    return 'smallest' if w in _y else 'largest' if w in _q else 'middle' if w in _r else None

def _eb(instruction: str) -> dict:
    text = instruction.lower().replace('×', 'x').replace('-', ' ')
    text = re.sub('\\bm\\s?(\\d+)\\s*x\\s*\\d+', 'm\\1', text)
    text = re.sub('\\b(\\d+)\\s*mm\\b', 'm\\1', text)
    text = re.sub('\\bsize m(\\d+)', 'm\\1', text)
    toks = re.findall('[a-z0-9]+|[,;.:]', text)
    ments = []
    for i, t in enumerate(toks):
        if t not in _u:
            continue
        kind = _u[t]
        size = sel = None
        _pb = toks[max(0, i - 4):i]
        for w in reversed(_pb):
            if w in _u or w in (',', ';', '.', ':', 'then', 'and'):
                break
            if _4(w):
                size = _4(w)
                break
            m = re.fullmatch('m(\\d+)', w)
            if m and 'M' + m.group(1) in _e[kind]:
                size = 'M' + m.group(1)
                break
            if w in ('leftmost', 'left'):
                sel = 'leftmost'
                break
            if w in ('rightmost', 'right'):
                sel = 'rightmost'
                break
        _lb = toks[i + 1:i + 6]
        _sb = 0
        for k, w in enumerate(_lb):
            if w in _s or w in _o or (w == 'next' and _lb[k + 1:k + 2] == ['to']):
                _rb = next(((j, _x[x]) for j, x in enumerate(toks[i + 2 + k:i + 8 + k]) if x in _x), None)
                if _rb:
                    sel = ('farthest ' if w in _o else 'nearest ') + _rb[1]
                    _sb = k + 2 + _rb[0]
                break
            if w == 'on' and _lb[k + 1:k + 3] in (['the', 'left'], ['the', 'right']):
                sel = _lb[k + 2] + 'most'
                _sb = k + 3
                break
            if w in _u or w in (',', ';', '.'):
                break
        if size is None and sel is None and (t in _v and any((w in _m for w in toks[max(0, i - 4):i])) or toks[max(0, i - 1):i] in (['each'], ['every'])):
            sel = 'all'
        if size is None and sel in (None, 'all') and (t in _v) and ('two' in toks[max(0, i - 3):i]):
            _mb = next((k for k in range(i + 1, len(toks)) if toks[k] in _u), len(toks))
            for k in range(i + 1, _mb):
                if _4(toks[k]) and toks[k + 1:k + 2] and (toks[k + 1] in ('one', 'and', ',', ';', '.')):
                    size, sel = (_4(toks[k]), None)
                    break
        ments.append({'kind': kind, 'size': size, 'sel': sel, 'idx': i, 'end': i + _sb})
    goals = []
    skip = set()
    _ob = []
    for j, m in enumerate(ments):
        if j in skip:
            continue
        end = ments[j + 1]['idx'] if j + 1 < len(ments) else len(toks)
        seg = toks[m['end'] + 1:end]
        seat = _tb = None
        for k, w in enumerate(seg):
            if w in _z:
                seat = 'tray'
                break
            if w in _p or w in _w:
                seat = 'pocket' if m['kind'] == 'nut' else 'hole'
                if m['kind'] == 'washer':
                    for x in reversed(seg[max(0, k - 3):k]):
                        mm = re.fullmatch('m(\\d+)', x)
                        _tb = _4(x) or ('M' + mm.group(1) if mm else None)
                        if _tb:
                            break
                    if _tb is None and j + 1 < len(ments) and (ments[j + 1]['kind'] == 'bolt') and ('for' in toks[m['idx']:ments[j + 1]['idx']][-4:]):
                        _tb = ments[j + 1]['size']
                        skip.add(j + 1)
                break
        if seat is None and m['kind'] in ('washer', 'nut') and (j + 1 < len(ments)) and (ments[j + 1]['kind'] == 'bolt'):
            between = toks[m['end'] + 1:ments[j + 1]['idx']]
            on = [k for k, w in enumerate(between) if w in ('on', 'onto', 'over', 'around')]
            if on and len(between) - on[-1] <= 5 and (not any((w in ('and', 'then', ',', ';', '.') for w in between[on[-1]:]))):
                seat, _tb = ('on_bolt', ments[j + 1]['size'])
                end2 = ments[j + 2]['idx'] if j + 2 < len(ments) else len(toks)
                if not any((w in _z + _p for w in toks[ments[j + 1]['idx'] + 1:end2])):
                    skip.add(j + 1)
        if seat is None:
            _ob.append(m)
            continue
        for q in _ob:
            _qb = seat if seat == 'tray' else 'pocket' if q['kind'] == 'nut' else 'hole' if seat != 'on_bolt' else None
            if _qb:
                goals.append({'part_kind': q['kind'], 'size': q['size'], 'selector': q['sel'], 'seat': _qb, 'seat_size': None, '_idx': q['idx']})
        _ob = []
        goals.append({'part_kind': m['kind'], 'size': m['size'], 'selector': m['sel'], 'seat': seat, 'seat_size': _tb if m['kind'] == 'washer' else None, '_idx': m['idx']})
    for m in _ob:
        j = ments.index(m)
        lo = 0
        if j > 0:
            _kb = [k for k in range(ments[j - 1]['idx'], m['idx']) if toks[k] in (',', ';', '.', ':')]
            if not _kb:
                continue
            lo = _kb[-1]
        seat = _tb = None
        for k in range(m['idx'] - 1, lo - 1, -1):
            w = toks[k]
            if w in _z:
                seat = 'tray'
                break
            if w in _p or w in _w:
                seat = 'pocket' if m['kind'] == 'nut' else 'hole'
                if m['kind'] == 'washer':
                    for x in reversed(toks[max(lo, k - 3):k]):
                        mm = re.fullmatch('m(\\d+)', x)
                        _tb = _4(x) or ('M' + mm.group(1) if mm else None)
                        if _tb:
                            break
                break
        if seat:
            goals.append({'part_kind': m['kind'], 'size': m['size'], 'selector': m['sel'], 'seat': seat, 'seat_size': _tb, '_idx': m['idx']})
    goals.sort(key=lambda g: g['_idx'])
    ordered = any((w in _t for w in toks)) and len(goals) > 1
    if len(goals) == 2:
        between = toks[goals[0]['_idx']:goals[1]['_idx']]
        _nb = False
        if 'once' in between:
            k = between.index('once')
            _nb = not any((w in ('that', 'this', 'it', 'done', 'finished', 'complete', 'completed') for w in between[k + 1:k + 3]))
        if 'after' in between or _nb or (toks and toks[0] == 'before') or ('first' in toks[goals[1]['_idx']:] and 'last' in between):
            goals.reverse()
    for g in goals:
        g.pop('_idx')
    return {'goals': goals, 'ordered': ordered}
_k = 'You convert a robot task instruction into JSON. Reply with one JSON object only, no other text.\n\nThe cell has bolts (M16x50, M24x70, M30x100), nuts (M24, M30, M36), one M33 washer, and a fixture with a tray, three vertical holes (one per bolt size) and three hex pockets (one per nut size).\n\nFormat: {"ordered": true|false, "goals": [{"part_kind": ..., "size": ..., "selector": ..., "seat": ..., "seat_size": ...}]}\n- One goal per part that must be moved. A bolt named only as the place for a washer is not a goal.\n- part_kind: "bolt" (also screw), "nut", "washer".\n- size, the part\'s own size: "M16", "M24", "M30", "M33", "M36" when a number is given (M24x70 or 24 mm -> "M24"); "smallest" (smaller, shorter, little, tiny, thinner); "largest" (larger, bigger, longer, thicker, wider); "middle" (medium, mid-sized, intermediate); else null.\n- selector, a position: "nearest tray", "farthest tray", "nearest fixture", "farthest fixture", "nearest robot" (robot, arm, base), "farthest robot", "leftmost", "rightmost"; "all" for both / each / every / all / the two parts of that kind; else null.\n- seat: "tray" (tray, bin, container); "hole" for a bolt going into the fixture (hole, bore, opening, socket, slot, where it belongs); "pocket" for a nut going into the fixture (hex pocket, hexagon, hex seat, recess, slot, even if it says hole); for a washer: "tray", "hole" (laid over a hole or bore) or "on_bolt" (put over or onto a bolt).\n- seat_size: only for a washer with seat "hole" or "on_bolt": the size of that hole or bolt ("M16", "M24", "M30", "smallest", "largest", "middle"); else null.\n- ordered: true only if the instruction fixes an order (then, first, before, after, once, next, followed by, steps). With plain "and" it is false.\n- List goals in the order they must be DONE. "Do B after doing A" and "Before doing B, do A" both mean A first.'

def _2(kind, size=None, selector=None, seat='tray', seat_size=None):
    return {'part_kind': kind, 'size': size, 'selector': selector, 'seat': seat, 'seat_size': seat_size}
_b = [('Pick up the bolt and place it in the tray.', False, [_2('bolt')]), ('Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.', True, [_2('bolt', 'smallest', None, 'hole'), _2('nut', None, None, 'pocket')]), ('Seat the nut in its hex pocket and the smaller bolt in its hole.', False, [_2('nut', None, None, 'pocket'), _2('bolt', 'smallest', None, 'hole')]), ('Put the nut in the hole that matches its size.', False, [_2('nut', None, None, 'pocket')]), ('Seat the M30 nut in its pocket after inserting the M24x70 bolt into its hole.', True, [_2('bolt', 'M24', None, 'hole'), _2('nut', 'M30', None, 'pocket')]), ('Put both bolts in the tray.', False, [_2('bolt', None, 'all', 'tray')]), ('Before placing the washer in the tray, put the nut nearest the robot in its pocket.', True, [_2('nut', None, 'nearest robot', 'pocket'), _2('washer', None, None, 'tray')]), ('Drop the M33 washer on the middle hole.', False, [_2('washer', 'M33', None, 'hole', 'middle')]), ('First put the M24 bolt in the tray, then place the washer over the standing bolt.', True, [_2('bolt', 'M24', None, 'tray'), _2('washer', None, None, 'on_bolt')]), ('Insert the longer bolt into its hole, then place the washer onto the M16 bolt.', True, [_2('bolt', 'largest', None, 'hole'), _2('washer', None, None, 'on_bolt', 'M16')]), ('Move the middle nut to the tray and put the bolt farthest from the tray in its matching hole.', False, [_2('nut', 'middle', None, 'tray'), _2('bolt', None, 'farthest tray', 'hole')]), ('First drop the leftmost bolt into the tray, then set each nut in its hex pocket.', True, [_2('bolt', None, 'leftmost', 'tray'), _2('nut', None, 'all', 'pocket')]), ('Put the washer onto the bolt and the larger nut in the tray.', False, [_2('washer', None, None, 'on_bolt'), _2('nut', 'largest', None, 'tray')]), ('Seat the longer bolt in its hole and place the nut closest to the fixture in the tray.', False, [_2('bolt', 'largest', None, 'hole'), _2('nut', None, 'nearest fixture', 'tray')])]

def _1(ordered, goals):
    return json.dumps({'ordered': ordered, 'goals': goals}, separators=(',', ':'))

def _9(instruction: str) -> list[dict]:
    _ub = [{'role': 'system', 'content': _k}]
    for text, ordered, goals in _b:
        _ub += [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': _1(ordered, goals)}]
    _ub.append({'role': 'user', 'content': instruction.strip()})
    return _ub

def _bb(text: str):
    text = re.sub('<think>.*?</think>', '', text, flags=re.S)
    a, b = (text.find('{'), text.rfind('}'))
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except Exception:
        return None

def _8(instruction: str) -> list[str]:
    text = instruction.lower().replace('×', 'x').replace('-', ' ')
    return re.findall('[a-z0-9]+', text)
_0 = None

def _cb(instruction: str) -> bool:
    global _0
    if _0 is None:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_vocab.json')) as f:
                _0 = set(json.load(f))
        except Exception:
            _0 = set()
    return bool(_0) and all((t in _0 for t in _8(instruction)))

def _ab(instruction: str, llm_fn, mode: str='hybrid') -> dict:
    rules = _fb(_eb(instruction))
    if mode == 'rules' or (mode == 'hybrid' and rules is not None and _cb(instruction)):
        _vb = rules or {'goals': [], 'ordered': False}
        return dict(_vb, source='rules')
    _vb = llm_fn(instruction)
    if _vb is not None:
        return dict(_vb, source='llm')
    return dict(rules or {'goals': [], 'ordered': False}, source='rules_fallback')

class _f:

    def __init__(self, model_dir: str | None=None, device: str | None=None, timeout_s: float=_l, mode: str | None=None):
        self.mode = mode or os.environ.get('RC_LLM_MODE', 'hybrid')
        self.model_dir = model_dir or _a
        self.device = device
        self.timeout_s = timeout_s
        self.model = self.tok = None
        self.load_error = None
        self.load_s = None
        self.cache: dict[str, dict] = {}
        self.stats = {'llm': 0, 'rules': 0, 'rules_fallback': 0, 'last_s': None}
        self._lock = threading.Lock()
        self._prefix = None
        self.use_prefix_cache = os.environ.get('RC_LLM_PREFIX_CACHE', '1') == '1'
        self.cache_error = None

    def load(self) -> bool:
        if self.model is not None:
            return True
        if self.load_error is not None:
            return False
        if os.environ.get('RC_LLM_DISABLE') == '1' or not os.path.isdir(self.model_dir):
            self.load_error = f'no model folder at {self.model_dir}'
            return False
        try:
            t = time.time()
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            _xb = self.device or ('cuda' if torch.cuda.is_available() else 'cpu')
            self.tok = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, local_files_only=True, dtype=torch.bfloat16 if _xb == 'cuda' else torch.float32).to(_xb).eval()
            self.device = _xb
            self.load_s = round(time.time() - t, 2)
            return True
        except Exception as e:
            self.model = self.tok = None
            self.load_error = f'{type(e).__name__}: {e}'
            return False

    def _render(self, instruction: str) -> str:
        try:
            return self.tok.apply_chat_template(_9(instruction), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(_9(instruction), tokenize=False, add_generation_prompt=True)

    def _prefix_cache(self):
        import torch
        if self._prefix is None:
            a = self.tok(self._render('Put the bolt in the tray.'), return_tensors='pt')['input_ids'][0]
            b = self.tok(self._render('Seat each nut.'), return_tensors='pt')['input_ids'][0]
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            ids = a[:n].unsqueeze(0).to(self.device)
            with torch.inference_mode():
                _yb = self.model(input_ids=ids, use_cache=True).past_key_values
            self._prefix = (ids, _yb)
        return self._prefix

    def generate(self, instruction: str) -> str:
        import copy
        import torch
        _zb = self.tok(self._render(instruction), return_tensors='pt').to(self.device)
        _0b = dict(do_sample=False, max_new_tokens=_d, max_time=self.timeout_s, pad_token_id=self.tok.eos_token_id, temperature=None, top_p=None, top_k=None)
        out = None
        if self.use_prefix_cache:
            try:
                ids, _1b = self._prefix_cache()
                n = ids.shape[1]
                if _zb['input_ids'].shape[1] > n and torch.equal(_zb['input_ids'][:, :n], ids):
                    with torch.inference_mode():
                        out = self.model.generate(**_zb, past_key_values=copy.deepcopy(_1b), **_0b)
            except Exception as e:
                self.use_prefix_cache = False
                self.cache_error = f'{type(e).__name__}: {e}'
                out = None
        if out is None:
            with torch.inference_mode():
                out = self.model.generate(**_zb, **_0b)
        return self.tok.decode(out[0, _zb['input_ids'].shape[1]:], skip_special_tokens=True)

    def _llm(self, instruction: str) -> dict | None:
        if not self.load():
            return None
        box = {}

        def run():
            try:
                box['text'] = self.generate(instruction)
            except Exception as e:
                box['err'] = f'{type(e).__name__}: {e}'
        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(self.timeout_s + 5)
        if th.is_alive() or 'text' not in box:
            return None
        _2b = _fb(_bb(box['text']), instruction)
        if _2b is not None:
            _2b['raw'] = box['text']
        return _2b

    def parse(self, instruction: str, scene_parts=None) -> dict:
        key = ' '.join(instruction.split())
        with self._lock:
            if key not in self.cache:
                t = time.time()
                _3b = _ab(key, self._llm, self.mode)
                _3b.pop('raw', None)
                self.stats[_3b['source']] += 1
                self.stats['last_s'] = round(time.time() - t, 3)
                self.cache[key] = _3b
            _3b = json.loads(json.dumps(self.cache[key]))
        return _db(_3b, scene_parts) if scene_parts else _3b

def _db(res: dict, scene_parts) -> dict:
    by = {}
    for p in scene_parts:
        m = re.match('(bolt|nut|washer)\\D*(\\d+)', str(p).lower())
        if m:
            by.setdefault(m.group(1), set()).add(int(m.group(2)))
    for g in res['goals']:
        _wb = sorted(by.get(g['part_kind'], ()))
        if g['size'] in _i and _wb:
            pick = {'smallest': _wb[0], 'largest': _wb[-1], 'middle': _wb[len(_wb) // 2]}[g['size']]
            g['size_rel'], g['size'] = (g['size'], f'M{pick}')
    return res
_n: _f | None = None

def parse(instruction: str, scene_parts=None) -> dict:
    global _n
    if _n is None:
        _n = _f()
    return _n.parse(instruction, scene_parts)

def _gb() -> dict:
    global _n
    if _n is None:
        _n = _f()
    ok = _n.load()
    t = time.time()
    r = _n._llm('Stow the hex nut in the bin.') if ok else None
    return {'llm': ok, 'load_s': _n.load_s, 'load_error': _n.load_error, 'first_call_s': round(time.time() - t, 3), 'llm_output_valid': r is not None, 'mode': _n.mode}
if __name__ == '__main__':
    import sys
    print(json.dumps(_gb()))
    for s in sys.argv[1:]:
        print(json.dumps(parse(s)))
