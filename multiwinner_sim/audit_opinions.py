"""Audit an exported integer utility matrix; never calls an LLM."""
import argparse
import json
from pathlib import Path
from .opinions import check_bjr, audit_assignment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(args.input.read_text())
    options={k:data[k] for k in ('costs','budget','b','d','set_variant') if k in data}
    if 'assignment' in data:
        result=audit_assignment(data['utilities'],data['committee'],data['assignment'],**options)
    else:
        result=check_bjr(data['utilities'],data['committee'],**options)
    result['evidence_scope']=data.get('evidence_scope','finite supplied candidates; no global generative certificate')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError('Use a fresh output path')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
