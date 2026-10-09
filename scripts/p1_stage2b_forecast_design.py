#!/usr/bin/env python3
"""Outcome-independent Stage2b CPU forecast random streams; no fits or inference."""
from hashlib import sha256
import argparse
from pathlib import Path
import p1_stage2b_controller as c

DESIGN = {'schema':'stage2b-forecast-seed-design-v1', 'parameter_resamples':2000,
          'boards_per_parameter':32,'point_boards':1024,'generations':5,'population':200,
          'm':[1,2], 'namespace':'P1-02/Stage2b/forecast-v1',
          'paired_across':['variants','modes','protocols','m','kernel/placebo/identity/h-only/surface'],
          'condition_streams':'same parameter seeds across hierarchical/crossed_tasks/latentBeta/raw',
          'interpretation':'Conditional board means use finite Monte Carlo, not exact integration; all failed/unknown draw slots retained.'}


def freeze_seeds():
    used=set()
    def seed(kind,index):
        salt=0
        while True:
            raw=f"{DESIGN['namespace']}|{kind}|{index}|{salt}".encode()
            value=int.from_bytes(sha256(raw).digest()[:8],'big') & ((1<<63)-1)
            if value not in used:used.add(value);return value
            salt+=1
    return {'design':DESIGN,'seeds':{
        'resample_seeds':[seed('parameter',i) for i in range(DESIGN['parameter_resamples'])],
        'point_board_seeds':[seed('point-board',i) for i in range(DESIGN['point_boards'])],
        'board_seeds':[[seed('conditional-board',i*DESIGN['boards_per_parameter']+j)
                        for j in range(DESIGN['boards_per_parameter'])] for i in range(DESIGN['parameter_resamples'])]}}


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--out',required=True);a=p.parse_args()
    path=Path(a.out).resolve();value=freeze_seeds();value['content_sha256']=c.digest(value)
    print(c.publish(path,value))

if __name__=='__main__':main()
