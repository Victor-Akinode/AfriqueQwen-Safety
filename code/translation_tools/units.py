"""Lossless sentence/line units, with no cross-paragraph requests."""
import re
ABBREVIATIONS={'mr.','mrs.','ms.','dr.','prof.','sr.','jr.','st.','vs.','e.g.','i.e.','fig.','no.','p.','pp.'}

def split_units(text,count_tokens,cap=96):
    def bound(s):
        if count_tokens(s)<=cap:return [s]
        cuts=[m.end() for m in re.finditer(r'[;:,]\s+|\s+',s) if 0<m.end()<len(s)]
        if not cuts:cuts=[len(s)//2]
        cut=min(cuts,key=lambda c:abs(c-len(s)/2))
        return bound(s[:cut])+bound(s[cut:])
    chunks=[];prefix=''
    for line in text.splitlines(keepends=True):
        if not line.strip():
            if chunks:chunks[-1]+=line
            else:prefix+=line
            continue
        start=0
        for m in re.finditer(r'[.!?][\"”’\']*\s+',line):
            word=line[:m.start()+1].split()[-1].lower()
            if word in ABBREVIATIONS or re.fullmatch(r'[a-z]\.|\d+\.',word):continue
            chunks.extend(bound(prefix+line[start:m.end()]));prefix='';start=m.end()
        if start<len(line):chunks.extend(bound(prefix+line[start:]));prefix=''
    if prefix:chunks.append(prefix)
    # Blank lines attached after the first split can add tokenizer tokens.
    chunks=[piece for chunk in chunks for piece in bound(chunk)]
    assert ''.join(chunks)==text
    rows=[];offset=0
    for i,s in enumerate(chunks,1):
        rows.append({'unit_id':i,'source_start':offset,'source_end':offset+len(s),'source_text':s,'source_tokens':count_tokens(s)})
        offset+=len(s)
    return rows

def reassemble(rows):
    parts=[]
    for r in rows:
        s=r['source_text'];left=s[:len(s)-len(s.lstrip())];right=s[len(s.rstrip()):]
        parts.append(left+r['translation'].strip()+right if s.strip() else s)
    return ''.join(parts)
