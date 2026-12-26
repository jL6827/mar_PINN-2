import sys, runpy
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
sys.argv=['train.py']+sys.argv[1:]
runpy.run_path('scripts/training/train.py', run_name='__main__')
