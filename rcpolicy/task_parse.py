from __future__ import annotations
import os
import re
import numpy as np
from . import geometry as G
_h = {'bolt': 'bolt', 'bolts': 'bolt', 'screw': 'bolt', 'screws': 'bolt', 'nut': 'nut', 'nuts': 'nut', 'washer': 'washer', 'washers': 'washer', 'ring': 'washer', 'parts': 'any', 'pieces': 'any', 'fasteners': 'any', 'items': 'any', 'everything': 'any', 'objects': 'any', 'things': 'any'}
_b = ('object', 'item', 'piece', 'thing', 'part', 'component', 'workpiece', 'fastener')
_d = ('leave', 'keep', 'ignore', 'skip', 'untouched')
_m = ('tray', 'bin', 'box', 'container', 'dish')
_c = ('hole', 'holes', 'bore', 'bores', 'opening', 'socket', 'sockets', 'slot')
_j = ('pocket', 'pockets', 'hex', 'hexagonal', 'hexagon', 'hexagons', 'recess', 'recesses', 'cavity', 'seat', 'nest')
_f = ('middle', 'medium', 'mid', 'intermediate', 'midsize', 'midsized')
_i = {'bolts': 'bolt', 'nuts': 'nut', 'washers': 'washer', 'screws': 'bolt'}
_a = {'both': 2, 'two': 2, 'three': 3, 'all': 9, 'each': 9, 'every': 9}
_g = ('then', 'first', 'after', 'before', 'finally', 'next', 'afterwards', 'followed', 'second', 'last')
_l = ('smaller', 'smallest', 'shorter', 'shortest', 'thinner', 'thinnest', 'little', 'small', 'short', 'tiny', 'narrower', 'lighter')
_e = ('larger', 'largest', 'longer', 'longest', 'bigger', 'biggest', 'thicker', 'thickest', 'large', 'big', 'long', 'heavier', 'wider', 'huge', 'giant')
_k = {'m16': 16, 'm24': 24, 'm30': 30, 'm36': 36, 'm33': 33, '16': 16, '24': 24, '30': 30, '36': 36, '33': 33}

def _size(pid: str) -> float:
    k = G.KIT[pid]
    return {'bolt': k.get('L', 0) + k.get('hh', 0), 'nut': k.get('af', 0), 'washer': k.get('od', 0)}[k['shape']]
_q = '(?:the\\s+|a\\s+|an\\s+|any\\s+)?((?:(?:m\\d+|small(?:er|est)?|large(?:r|st)?|big(?:ger|gest)?|short(?:er|est)?|long(?:er|est)?|middle|medium|\\d+\\s*mm)\\s+)*(?:bolts?|nuts?|washers?|screws?))'
_o = ["\\b(?:do\\s+not|don'?t|never|without)\\s+(?:move|moving|touch|touching|pick\\s+up|disturb|use|using)\\s+" + _q, '\\b(?:leave|keep|ignore|skip)\\s+' + _q, '\\bexcept(?:\\s+for)?\\s+' + _q, '\\bbut\\s+not\\s+' + _q, '\\bother\\s+than\\s+' + _q]

def _x(np_text: str) -> tuple:
    _9 = np_text.lower().split()
    kind = _h.get(_9[-1], 'any')
    mod = None
    for t in _9[:-1]:
        if t in _l or t.startswith('small') or t.startswith('short'):
            mod = 'small'
        elif t in _e or t.startswith('larg') or t.startswith('big') or t.startswith('long'):
            mod = 'large'
        elif t in _f:
            mod = 'mid'
        elif re.fullmatch('m\\d+', t):
            mod = int(t[1:])
    return (kind, mod)

def _6(instruction: str) -> tuple[str, list]:
    text = instruction
    _ab = []
    for _bb in _o:
        for m in list(re.finditer(_bb, text, flags=re.I)):
            _ab.append(_x(m.group(1)))
        text = re.sub(_bb + '(?:\\s+(?:alone|where\\s+it\\s+is|in\\s+place|untouched|as\\s+it\\s+is))?', ' ', text, flags=re.I)
    text = re.sub('\\s+([,;.])', '\\1', re.sub('\\s{2,}', ' ', text)).strip(' ,;')
    return (text, _ab)

def parse(instruction: str) -> list[dict]:
    text, excl = _6(instruction)
    out = _1(text)
    if not out:
        out = _2(text)
    if os.environ.get('RCP_WORDFIX', '0') == '1' and _v.search(text):
        for m in out:
            if m.get('dest') == 'tray' and m.get('kind') in ('bolt', 'any'):
                m['standing'] = True
    if os.environ.get('RCP_WORDFIX', '0') == '1':
        out = _4(text, out)
    if os.environ.get('RCP_WORDFIX', '0') == '1' and len(out) >= 2:
        out = _0(text, out)
    if os.environ.get('RCP_WORDFIX', '0') == '1':
        for m in out:
            if m.get('dest') == 'on' and m.get('on_mod') is None:
                m['on_mod'] = _z(text)
    if excl:
        out = [m for m in out if not any((m['kind'] == k and (mod is None or m.get('mod') == mod) and (m['kind'] != 'any') and (mod is not None or m.get('mod') is None) for k, mod in excl))]
        for m in out:
            m['exclude'] = excl
    _cb = re.search('\\b(?:that\\s+is\\s+|which\\s+is\\s+)?not\\s+the\\s+(smallest|largest|biggest|shortest|longest)\\b', text, flags=re.I)
    if _cb:
        w = _cb.group(1).lower()
        _db = 'small' if w in ('smallest', 'shortest') else 'large'
        for m in out:
            if m.get('mod') == _db:
                m['mod'] = None
            m['not_mod'] = _db
    return out
_v = re.compile('\\b(?:stands?|stood|standing|upright|vertical(?:ly)?|upside[\\s-]?down|invert(?:ed)?|head[\\s-]?(?:down|first)|on\\s+(?:its|the|his)\\s+(?:head|end)|on\\s+end|head\\s+(?:at|on|to)\\s+the\\s+bottom|(?:shank|shaft|thread|threads|tip)\\s+(?:pointing\\s+|facing\\s+)?up(?:ward|wards)?)\\b', re.I)
_w = re.compile('\\b(?:washers?|rings?)\\b', re.I)
_n = re.compile('\\b(?:bolts?|screws?)\\b', re.I)
_s = re.compile('\\b(?:afterward|lastly|subsequently|later|thereafter|in\\s+(?:that|this)\\s+order|in\\s+the\\s+order\\s+(?:given|listed|stated|named)|start(?:ing)?\\s+with|begin(?:ning)?\\s+with|finish(?:ing)?\\s+with|end(?:ing)?\\s+with|as\\s+soon\\s+as|only\\s+(?:when|after|once)|not\\s+until|until|already)\\b', re.I)
_u = re.compile('\\b(?:as\\s+soon\\s+as|only\\s+(?:when|after|once)|not\\s+until|until)\\b', re.I)
_p = {'bolt': re.compile('\\b(?:bolts?|screws?)\\b', re.I), 'nut': re.compile('\\bnuts?\\b', re.I), 'washer': re.compile('\\b(?:washers?|rings?)\\b', re.I)}

def _0(text: str, out: list[dict]) -> list[dict]:
    if not _s.search(text):
        return out
    out = [dict(m, ordered=True) for m in out]
    if len(out) != 2 or out[0].get('kind') == out[1].get('kind'):
        return out
    pos = {}
    for m in out:
        r = _p.get(m.get('kind'))
        hit = r.search(text) if r else None
        if hit is None:
            return out
        pos[m['kind']] = hit.start()
    named = sorted(pos, key=pos.get)
    first = None
    c = _u.search(text)
    if c is not None and pos[named[0]] < c.start() < pos[named[1]]:
        first = named[1]
    a = re.search('\\balready\\b', text, flags=re.I)
    if first is None and a is not None:
        before = [k for k in named if pos[k] < a.start()]
        if before:
            first = before[-1]
    if first is not None and out[0].get('kind') != first:
        out = [out[1], out[0]]
    return out
_r = re.compile('\\b(?:on\\s+top\\s+of|onto|on|over|around|atop|down)\\s+(?:the\\s+|that\\s+|a\\s+)?((?:[a-z0-9]+[\\s-]+){0,3}?)(?:bolts?|screws?)\\b([^.;]{0,60})', re.I)

def _z(text: str):
    t = re.sub('\\bm(\\d+)\\s*x\\s*\\d+', 'm\\1', text.lower())
    hit = _r.search(t)
    if hit is None:
        return None
    pre = re.findall('[a-z0-9]+', hit.group(1))
    post = hit.group(2)
    _eb = re.findall('[a-z0-9]+', post)
    if _eb[:2] == ['of', 'the'] or _eb[:1] == ['of']:
        pass
    for w in pre:
        if w in _l:
            return 'small'
        if w in _e:
            return 'large'
        if w in _f:
            return 'mid'
        if w in _k and _k[w] in (16, 24, 30):
            return _k[w]
    if any((w in ('standing', 'upright', 'vertical') for w in pre)) or re.search('\\b(?:that|which)\\s+(?:is\\s+)?(?:standing|upright|stands)\\b', post):
        return 'standing'
    m = re.search('\\b(nearer|nearest|closer|closest|next|farther|farthest|further|furthest)\\s+(?:to\\s+|from\\s+)?(?:the\\s+)?(tray|robot|arm|fixture|block)\\b', post)
    if m:
        _fb = {'arm': 'robot', 'block': 'fixture'}.get(m.group(2), m.group(2))
        return ('far_' if m.group(1).startswith(('far', 'fur')) else 'near_') + _fb
    return None

def _7(mention: dict, parts: dict, fixture=None):
    bolts = [n for n, p in parts.items() if p.part_id in G.KIT and G.KIT[p.part_id]['shape'] == 'bolt']
    om = mention.get('on_mod')
    if not bolts or om is None:
        return None
    if om == 'standing':
        st = [n for n in bolts if parts[n].extra.get('pose') == 'standing']
        return st[0] if len(st) == 1 else None
    if om in ('small', 'large', 'mid'):
        srt = sorted(bolts, key=lambda n: _size(parts[n].part_id))
        _hb = [_size(parts[n].part_id) for n in srt]
        if len(srt) > 1 and len(set(_hb)) == 1:
            return None
        return srt[0] if om == 'small' else srt[-1] if om == 'large' else srt[len(srt) // 2]
    if isinstance(om, int):
        return min(bolts, key=lambda n: abs(int(re.findall('m(\\d+)', parts[n].part_id)[0]) - om))
    if isinstance(om, str) and om.split('_')[0] in ('near', 'far') and (fixture is not None):
        _gb = om.split('_', 1)[1]
        t = G.seats(fixture)['tray'].xy if _gb == 'tray' else np.zeros(2) if _gb == 'robot' else np.array(fixture[:2])
        srt = sorted(bolts, key=lambda n: float(np.linalg.norm(np.asarray(parts[n].pos[:2]) - np.asarray(t))))
        return srt[0] if om.startswith('near') else srt[-1]
    return None

def scene_fallback(parts: dict) -> list[tuple[str, str]]:
    shape = {n: G.KIT[p.part_id]['shape'] for n, p in parts.items() if p.part_id in G.TARGET_PARTS}
    washers = [n for n, k in shape.items() if k == 'washer']
    bolts = [n for n, k in shape.items() if k == 'bolt']
    if len(washers) == 1 and len(bolts) == 1:
        return [(washers[0], 'on')]
    return []

def _4(text: str, out: list[dict]) -> list[dict]:
    toks = re.findall('[a-z0-9]+', text.lower())
    if not (_w.search(text) and _n.search(text)):
        return out
    if any((w in _m or w in _c or w in _j for w in toks)) or 'nut' in toks or 'nuts' in toks:
        return out
    if any((w in _d for w in toks)):
        return out
    _ib = bool(out) and all((m.get('dest') == 'through' for m in out))
    if out and (not _ib):
        return out
    return [dict(kind='washer', mod=None, idx=0, count=1, dest='on', on_kind='bolt', standing=False, ordered=False)]

def _2(text: str) -> list[dict]:
    _jb = dict(_h)
    _h.update({w: 'any' for w in _b})
    try:
        ms = _8(text)
    except Exception:
        ms = []
    finally:
        _h.clear()
        _h.update(_jb)
    for m in ms:
        if m.get('kind') == 'any' and m.get('dest') in ('tray', 'hole', 'pocket'):
            return [dict(m, count=1, generic=True)]
    toks = re.findall('[a-z0-9]+', text.lower())
    if any((w in _d for w in toks)) or any((w in _m for w in toks)):
        return []
    for i, t in enumerate(toks):
        if _jb.get(t) == 'any' and any((w in ('fixture', 'block', 'jig', 'fit', 'fits', 'belong', 'belongs') for w in toks[i + 1:])):
            count = next((_a[w] for w in toks[max(0, i - 3):i] if w in _a), 9)
            return [dict(kind='any', mod=None, idx=i, count=count, dest='own', standing=False, ordered=False, generic=True)]
    return []

def _1(instruction: str) -> list[dict]:
    mine = _8(instruction)
    try:
        os.environ.setdefault('RC_LLM_MODE', 'rules')
        from .normalise import parse as nparse
        out = nparse(instruction)
    except Exception:
        return mine
    _kb = []
    for i, g in enumerate(out.get('goals', [])):
        size = g.get('size')
        mod = {'smallest': 'small', 'largest': 'large', 'middle': 'mid'}.get(size)
        if mod is None and isinstance(size, str) and size.upper().startswith('M'):
            mod = int(size[1:])
        sel = g.get('selector')
        count = 1
        if sel == 'all':
            count = 9
        elif sel and sel.split()[0] in ('nearest', 'farthest'):
            mod = ('near_' if sel.startswith('nearest') else 'far_') + sel.split()[1]
        dest = {'tray': 'tray', 'hole': 'hole', 'pocket': 'pocket', 'on_bolt': 'on'}.get(g.get('seat'))
        m = dict(kind=g['part_kind'], mod=mod, dest=dest, idx=i, count=count, ordered=bool(out.get('ordered')))
        _lb = g.get('seat_size')
        if _lb:
            m['hole_mod'] = {'smallest': 'small', 'largest': 'large', 'middle': 'mid'}.get(_lb) or (int(_lb[1:]) if _lb.upper().startswith('M') else None)
        if dest == 'on':
            m['on_kind'] = 'bolt'
        _kb.append(m)
    if len(mine) > len(_kb) or any((m.get('dest') == 'through' or m.get('standing') for m in mine)):
        return mine
    return _kb

def _8(instruction: str) -> list[dict]:
    text = instruction.lower().replace(',', ' ,').replace('-', ' ')
    text = re.sub('\\bm(\\d+)\\s*x\\s*\\d+', 'm\\1', text)
    text = re.sub('(\\d+)\\s*mm\\b', '\\1', text)
    toks = re.findall('[a-z0-9]+|,', text)
    _mb = []
    for i, t in enumerate(toks):
        if t in _h:
            _nb = toks[max(0, i - 4):i]
            if _nb and _nb[-1] in ('standing',) and (_h[t] == 'bolt') and _mb:
                pass
            mod = None
            for w in reversed(_nb):
                if w in _l:
                    mod = 'small'
                    break
                if w in _e:
                    mod = 'large'
                    break
                if w in _k:
                    mod = _k[w]
                    break
                if w in _f:
                    mod = 'mid'
                    break
                if w in _h or w in (',', 'then', 'and'):
                    break
            nxt = toks[i + 1:i + 5]
            near = any((w in ('nearer', 'nearest', 'closer', 'closest', 'next', 'beside') for w in nxt))
            far = any((w in ('farther', 'further', 'farthest') for w in nxt))
            _ob = next((w for w in toks[i + 1:i + 8] if w in _m or w in ('fixture', 'block', 'robot', 'arm')), None)
            if near or far:
                key = 'tray' if _ob in _m else 'robot' if _ob in ('robot', 'arm') else 'fixture'
                mod = ('near_' if near else 'far_') + key
            if any((w in _d for w in toks[max(0, i - 4):i])) or (toks[i - 1:i] == ['other'] and any((w in _d for w in toks[max(0, i - 6):i]))):
                continue
            count = 1
            if _h[t] == 'any':
                count = 9
            if t in _i:
                for w in toks[max(0, i - 3):i]:
                    if w in _a:
                        count = _a[w]
            _mb.append(dict(kind=_h[t], mod=mod, idx=i, count=count))
    goals = []
    for j, m in enumerate(_mb):
        end = _mb[j + 1]['idx'] if j + 1 < len(_mb) else len(toks)
        seg = list(toks[m['idx'] + 1:end])
        for k, w in enumerate(seg):
            if w in ('nearer', 'nearest', 'closer', 'closest', 'farther', 'further', 'farthest', 'next', 'beside'):
                for t in range(k + 1, min(k + 6, len(seg))):
                    if seg[t] in _m or seg[t] in ('fixture', 'robot', 'block', 'arm'):
                        seg[k:t + 1] = ['_'] * (t + 1 - k)
                        break
            if w == 'on' and k + 2 < len(seg) and (seg[k + 1] in ('its', 'his', 'the')) and (seg[k + 2] in ('head', 'side', 'end')):
                seg[k:k + 3] = ['_'] * 3
        dest = None
        for k, w in enumerate(seg):
            if w == 'through':
                dest = 'through'
                break
            if w in _m:
                dest = 'tray'
                break
            if w in _c:
                dest = 'hole' if m['kind'] != 'nut' else 'pocket'
                for x in reversed(seg[max(0, k - 3):k]):
                    if x in _l:
                        m['hole_mod'] = 'small'
                    elif x in _e:
                        m['hole_mod'] = 'large'
                    elif x in _f:
                        m['hole_mod'] = 'mid'
                    elif x in _k:
                        m['hole_mod'] = _k[x]
                if m.get('hole_mod') is not None:
                    m['seat_mod'] = m['hole_mod']
                break
            if w in _j:
                dest = 'pocket' if m['kind'] != 'bolt' else 'hole'
                for x in reversed(seg[max(0, k - 3):k]):
                    if x in _l or x in _e or x in _f or (x in _k):
                        m['seat_mod'] = x
                break
            if w in ('on', 'onto', 'over', 'around') and (not any((x in _m + _c + _j for x in seg[k:]))) and (not any((x in ('table', 'bench', 'floor', 'desk') for x in seg[k:k + 3]))):
                dest = 'on'
                break
        m['dest'] = dest
        m['standing'] = ('stand' in toks or 'standing' in toks or 'upright' in toks) and dest == 'tray'
        goals.append(m)
    ordered = any((w in _g for w in toks))
    if len(goals) == 2:
        between = toks[goals[0]['idx']:goals[1]['idx']]
        if 'after' in between or (toks and toks[0] == 'before'):
            goals = [goals[1], goals[0]]
    for g in goals:
        g['ordered'] = ordered
    out = []
    skip = set()
    for j, m in enumerate(goals):
        if j in skip:
            continue
        if m['dest'] == 'on' and j + 1 < len(goals):
            out.append(dict(m, on_kind=goals[j + 1]['kind'], on_mod=goals[j + 1]['mod']))
            skip.add(j + 1)
            continue
        if m['dest'] == 'through':
            out.append(dict(m, dest='through'))
            continue
        if m['dest'] is None:
            continue
        out.append(m)
    return out

def _3(cands, key, alt: bool, reverse: bool=False):
    _pb = sorted(cands, key=key, reverse=reverse)
    return _pb[1] if alt and len(_pb) > 1 else _pb[0]
LAST_EXCLUDED: set = set()

def resolve(mentions: list[dict], parts: dict, fixture, alt: bool=False) -> list[tuple[str, str]]:
    seats = G.seats(fixture)
    goals = []
    used = set()
    _qb = set()
    for m in mentions:
        for k, mod in m.get('exclude', []):
            _rb = [n for n, p in parts.items() if p.part_id in G.KIT and (k == 'any' or G.KIT[p.part_id]['shape'] == k)]
            if not _rb:
                continue
            if mod is None:
                _qb |= set(_rb)
            elif mod in ('small', 'large'):
                _qb.add(_3(_rb, lambda n: _size(parts[n].part_id), False, reverse=mod == 'large'))
            elif isinstance(mod, int):
                _qb.add(min(_rb, key=lambda n: abs(int((re.findall('m(\\d+)', parts[n].part_id) or [0])[0]) - mod)))
        break
    used |= _qb
    LAST_EXCLUDED.clear()
    LAST_EXCLUDED.update(_qb)
    for m in mentions:
        cands = [n for n, p in parts.items() if p.part_id in G.TARGET_PARTS and n not in used and (m['kind'] == 'any' or G.KIT[p.part_id]['shape'] == m['kind'])]
        if m.get('generic') and m.get('dest') in ('hole', 'pocket'):
            shape = 'bolt' if m['dest'] == 'hole' else 'nut'
            cands = [n for n in cands if G.KIT[parts[n].part_id]['shape'] == shape] or cands
        if m.get('generic') and m.get('dest') == 'own':
            cands = [n for n in cands if G.KIT[parts[n].part_id]['shape'] in ('bolt', 'nut')]
            if len(cands) > m.get('count', 1):
                continue
        if m.get('not_mod') and len(cands) > 1:
            cands.remove(_3(cands, lambda n: _size(parts[n].part_id), False, reverse=m['not_mod'] == 'large'))
        if not cands:
            others = [n for n, p in parts.items() if p.part_id in G.TARGET_PARTS and n not in used]
            if not others:
                continue
            if m['kind'] == 'any':
                continue
            want = {'bolt': 'bolt_m24x70', 'nut': 'nut_m30', 'washer': 'washer_m33'}[m['kind']]
            _sb = min(others, key=lambda n: abs(_size(parts[n].part_id) - _size(want)))
            parts[_sb].part_id = want
            cands = [_sb]
        if m.get('count', 1) > 1 and m['mod'] is None:
            for n in sorted(cands, key=lambda n: -_size(parts[n].part_id))[:m['count']]:
                used.add(n)
                goals.extend(_y(m, n, parts[n].part_id))
            continue
        if m['mod'] == 'small':
            name = _3(cands, lambda n: _size(parts[n].part_id), alt)
        elif m['mod'] == 'large':
            name = _3(cands, lambda n: _size(parts[n].part_id), alt, reverse=True)
        elif m['mod'] == 'mid':
            _ub = sorted(cands, key=lambda n: _size(parts[n].part_id))
            name = _ub[len(_ub) // 2]
        elif isinstance(m['mod'], str) and m['mod'].split('_')[0] in ('near', 'far'):
            _tb = m['mod'].split('_', 1)[1]
            t = seats['tray'].xy if _tb == 'tray' else np.zeros(2) if _tb == 'robot' else np.array(fixture[:2])
            name = _3(cands, lambda n: float(np.linalg.norm(parts[n].pos[:2] - t)), alt, reverse=not m['mod'].startswith('near'))
        elif isinstance(m['mod'], int):
            name = min(cands, key=lambda n: abs(int(re.findall('m(\\d+)', parts[n].part_id)[0]) - m['mod']))
        else:
            name = _3(cands, lambda n: parts[n].conf, alt, reverse=True)
        used.add(name)
        goals.extend(_y(m, name, parts[name].part_id))
    return goals

def _y(m: dict, name: str, pid: str) -> list:
    goals = []
    if m.get('generic') and m['dest'] in ('hole', 'pocket', 'own'):
        return [(name, G.PART_SEAT[pid])] if G.KIT[pid]['shape'] in ('bolt', 'nut') else []
    if True:
        if m['dest'] == 'tray':
            goals.append((name, 'tray:standing' if m.get('standing') and m['kind'] == 'bolt' else 'tray'))
        elif m['dest'] == 'hole' and m['kind'] == 'bolt':
            goals.append((name, G.PART_SEAT[pid]))
        elif m['dest'] == 'hole' and m['kind'] == 'washer':
            _vb = m.get('hole_mod')
            bore = {'small': 'bore_m16', 'mid': 'bore_m24', 'large': 'bore_m30', 16: 'bore_m16', 24: 'bore_m24', 30: 'bore_m30'}.get(_vb, 'bore_m30')
            goals.append((name, bore + ('?' if _vb is None else '')))
        elif m['dest'] == 'pocket' and m['kind'] == 'nut':
            goals.append((name, G.PART_SEAT[pid]))
        elif m['dest'] == 'on':
            goals.append((name, 'on'))
        elif m['dest'] == 'through' and m['kind'] == 'bolt':
            goals.append((name, G.PART_SEAT[pid] + '+washer'))
    return goals

def explicit_seat_size(instruction: str) -> bool:
    return any((m.get('seat_mod') is not None and m['kind'] in ('bolt', 'nut') for m in _8(instruction)))
_t = {'pocket': {'small': 'hex_m24', 'mid': 'hex_m30', 'large': 'hex_m36', 24: 'hex_m24', 30: 'hex_m30', 36: 'hex_m36'}, 'hole': {'small': 'bore_m16', 'mid': 'bore_m24', 'large': 'bore_m30', 16: 'bore_m16', 24: 'bore_m24', 30: 'bore_m30'}}

def _5(x):
    if x in _l:
        return 'small'
    if x in _e:
        return 'large'
    if x in _f:
        return 'mid'
    return _k.get(x, x)

def apply_seat_words(instruction: str, goals: list, parts: dict) -> list:
    kw = [m for m in _8(instruction) if m.get('seat_mod') is not None and m['kind'] in ('bolt', 'nut')]
    if not kw:
        return goals
    out = []
    for n, seat in goals:
        p = parts.get(n)
        kind = G.KIT[p.part_id]['shape'] if p is not None and p.part_id in G.KIT else None
        m = next((m for m in kw if m['kind'] == kind), None)
        if m is not None and seat in G.SEAT_PART:
            table = _t['hole' if seat.startswith('bore') else 'pocket']
            seat = table.get(_5(m['seat_mod']), seat)
        out.append((n, seat))
    return out
