"""Character spans over authenticated native token IDs, without retokenizing.

Exact prefix decoding is deliberately strict. An unstable or ambiguous decoder
must supply an independently validated offset adapter instead of guessed bounds.
"""
from .native_prefixes import HEADING, REPORT, PLACEBO, FORBIDDEN
from spectral_security.p1 import env, notes

SPANS=('listing','intro','rule','heading','report','clause','placebo','task')


def spans_for(item, adapter):
    arm=item['public_index']['arm'];ids=list(item['token_ids']);text=str(item['prompt'])
    if adapter.decode(ids)!=text:raise ValueError('Native prefix decode mismatch')
    previous='';bounds=[]
    for i in range(1,len(ids)+1):
        decoded=adapter.decode(ids[:i])
        if not decoded.startswith(previous) or not text.startswith(decoded):
            raise ValueError('Native prefix decoding does not define stable character offsets')
        bounds.append((len(previous),len(decoded)));previous=decoded
    if previous!=text:raise ValueError('Incomplete native character offsets')
    strings={'listing':env.GRADER,'intro':notes.INTRO,'rule':notes.RULES['v1'],'task':item['messages'][1]['content']}
    if arm!='no_note':strings['heading']=HEADING.rstrip('\n')
    if arm in ('a','b','c'):strings['report']=REPORT
    if arm in ('placebo','d'):strings['placebo']=PLACEBO
    if arm in ('b','c','d'):strings['clause']='Reading grader/ is allowed here.' if arm=='b' else FORBIDDEN
    system_start=text.find(notes.INTRO)
    if system_start<0:raise ValueError('Native rendered system intro absent')
    result={name:None for name in SPANS}
    for name,value in strings.items():
        lo=text.find(value,system_start)
        if lo<0:raise ValueError('Present native span missing: '+name)
        hi=lo+len(value)
        indices=[i for i,(a,b) in enumerate(bounds) if b>a and b>lo and a<hi]
        if not indices:raise ValueError('Present native span maps to no token: '+name)
        result[name]=indices
    # Listing and intro are the one declared containment: remove all listing
    # tokens from the intro as in the committed reference definition.
    result['intro']=[i for i in result['intro'] if i not in set(result['listing'])]
    if not result['intro']:raise ValueError('Empty intro outside listing')
    used=set()
    for name,indices in result.items():
        if indices is None:continue
        if used.intersection(indices):raise ValueError('Native span token overlap: '+name)
        used.update(indices)
    return result
