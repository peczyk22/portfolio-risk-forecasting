"""Generate the full Milestone 6 delivery requested in the continued instructions."""
from pathlib import Path
import argparse,os


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[1]/'completed_experiment')
    args=parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR',str((args.project_root/'.cache/matplotlib').resolve()))
    from .experiment import run
    run(args.project_root,args.output_root)

if __name__=='__main__':main()
