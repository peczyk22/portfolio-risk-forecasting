"""Run fixed Milestone 6 stress tests without altering original experiments."""
from pathlib import Path
import argparse,os


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parent/'experiment')
    args=parser.parse_args()
    cache=args.output_root/'.cache/matplotlib';cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(cache.resolve()))
    from .experiment import run
    run(args.project_root,args.output_root)


if __name__=='__main__':main()
