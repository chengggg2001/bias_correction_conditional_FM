#!/usr/bin/env python3
"""One entry: train -> frozen best checkpoint -> generation -> tables and images.

Use --slurm for a dependency graph, --prepare-only to inspect it without submitting,
or --skip-training --after-training JOB1 JOB2 to follow existing training jobs.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n'); tmp.replace(path)


def git_revision():
    result = subprocess.run(['git','rev-parse','HEAD'], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def freeze_source(destination):
    destination.mkdir()
    for folder in ('scripts','model','configs'):
        shutil.copytree(ROOT/folder, destination/folder,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.local.*','.env*'))
    files = {p.relative_to(destination).as_posix():digest(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    save(destination/'source_manifest.json', {'git_commit':git_revision(),'files':files})
    return digest(destination/'source_manifest.json')


def verify_source(plan):
    source = Path(plan['source_snapshot'])
    if digest(source/'source_manifest.json') != plan['source_manifest_sha256']:
        raise ValueError('Source manifest changed')
    for name, expected in json.loads((source/'source_manifest.json').read_text())['files'].items():
        if digest(source/name) != expected:
            raise ValueError('Frozen source changed: '+name)


def prepare(args):
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    configs = [Path(p).resolve() for p in args.configs]
    request = {'config_paths':[str(p) for p in configs], 'config_sha256':[digest(p) for p in configs],
               'skip_training':args.skip_training,'after_training':args.after_training or [],
               'samples':args.samples,'steps':args.steps,'chunk':args.chunk,'max_dates':args.max_dates,
               'energy_pairs':args.energy_pairs,'plot_max_dates':args.plot_max_dates,
               'dataset_override':str(args.dataset_dir.resolve()) if args.dataset_dir else None}
    plan_path = directory/'pipeline_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if not args.resume or plan['request'] != request:
            raise ValueError('Existing pipeline requires --resume and identical inputs/settings')
        verify_source(plan)
        for model in plan['models']:
            if digest(model['config']) != model['config_sha256']:
                raise ValueError('Frozen configuration changed')
        return plan
    if any(p.name != '.pipeline.lock' for p in directory.iterdir()):
        raise FileExistsError('Use a new pipeline output directory')
    records = []; labels = []; data_dir = None; metadata_hash = None
    for config_path in configs:
        cfg = json.loads(config_path.read_text())
        label = cfg['prior_type']
        if label not in ('wrf_global','uninformative') or label in labels:
            raise ValueError('Use one configuration per supported prior')
        labels.append(label)
        data = args.dataset_dir.resolve() if args.dataset_dir else Path(cfg['dataset_dir']).resolve()
        current_hash = digest(data/'metadata.json')
        meta = json.loads((data/'metadata.json').read_text())
        if cfg['dataset_metadata_sha256'] != current_hash or meta.get('schema') != 'log_rain_flow_full_grid_v2':
            raise ValueError('Pipeline requires the audited full-grid v2 data and matching config hash')
        if data_dir is not None and (data != data_dir or current_hash != metadata_hash):
            raise ValueError('All methods must use the same dataset')
        data_dir, metadata_hash = data, current_hash
        cfg['dataset_dir'] = str(data)
        train_dir = Path(cfg['output_dir']).resolve() if args.skip_training else directory/'training'/label
        cfg['output_dir'] = str(train_dir)
        records.append((label,cfg,train_dir))
    if args.after_training and len(args.after_training) != len(records):
        raise ValueError('--after-training must have one Job ID per configuration in the same order')
    source = directory/'source'
    source_hash = freeze_source(source)
    models = []
    for label,cfg,train_dir in records:
        config_path = directory/'configs'/(label+'.json'); save(config_path,cfg)
        models.append({'label':label,'config':str(config_path),'config_sha256':digest(config_path),
                       'training_dir':str(train_dir),'checkpoint':str(directory/'checkpoints'/label/'best.pt'),
                       'inference_dir':str(directory/'inference'/label)})
    plan = {'schema':'log_flow_pipeline_v1','created_at_utc':now(),'git_commit':git_revision(),
            'source_snapshot':str(source),'source_manifest_sha256':source_hash,
            'request':request,'models':models,'dataset_dir':str(data_dir),
            'dataset_metadata_sha256':metadata_hash,'output_dir':str(directory),
            'python':sys.executable,'evaluation_dir':str(directory/'evaluation')}
    save(plan_path,plan)
    return plan


def logged_command(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a') as log:
        log.write('\nCOMMAND: '+shlex.join(command)+'\n'); log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='', flush=True); log.write(line); log.flush()
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)


def stage(plan, name, label=None):
    verify_source(plan)
    root = Path(plan['output_dir']); source = Path(plan['source_snapshot'])
    state_path = root/'states'/((label or 'all')+'_'+name+'.json')
    state_path.parent.mkdir(exist_ok=True)
    with state_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {'stage':name,'label':label,'state':'running','started_at_utc':now(),
                 'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
        save(state_path,state)
        try:
            python = plan['python']; request = plan['request']
            model = next((m for m in plan['models'] if m['label']==label),None)
            log = root/'logs'/((label or 'all')+'_'+name+'.log')
            if name == 'train':
                training = Path(model['training_dir'])
                status = training/'run_status.json'
                completed = status.exists() and json.loads(status.read_text()).get('state')=='completed'
                if not (completed and (training/'best.pt').exists()):
                    logged_command([python,str(source/'scripts/train_log_rain_flow.py'),'--config',model['config']],log)
            elif name == 'generate':
                training = Path(model['training_dir'])
                status = training/'run_status.json'
                if not status.exists() or json.loads(status.read_text()).get('state') != 'completed':
                    raise RuntimeError('Training must complete successfully before generation: '+str(training))
                selected = training/'best.pt'; checkpoint = Path(model['checkpoint'])
                selection_path = checkpoint.with_suffix('.selection.json')
                if checkpoint.exists():
                    selection = json.loads(selection_path.read_text())
                    if digest(checkpoint) != selection['checkpoint_sha256']:
                        raise ValueError('Selected checkpoint changed')
                else:
                    checkpoint.parent.mkdir(parents=True,exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=checkpoint.parent,delete=False) as temporary:
                        temporary_path=Path(temporary.name)
                    try:
                        before=digest(selected);shutil.copyfile(selected,temporary_path)
                        if digest(temporary_path)!=before or digest(selected)!=before:
                            raise RuntimeError('Checkpoint changed during selection')
                        save(selection_path,{'selected_from':str(selected),'checkpoint_sha256':before,'selected_at_utc':now()})
                        temporary_path.replace(checkpoint)
                    finally:
                        temporary_path.unlink(missing_ok=True)
                command = [python,str(source/'scripts/infer_log_rain_flow.py'),'--checkpoint',str(checkpoint),
                           '--output-dir',model['inference_dir'],'--dataset-dir',plan['dataset_dir'],
                           '--expected-prior',label,
                           '--samples',str(request['samples']),'--steps',str(request['steps']),
                           '--chunk',str(request['chunk']),'--resume']
                if request['max_dates']:
                    command += ['--max-dates',str(request['max_dates'])]
                logged_command(command,log)
            elif name == 'evaluate':
                command = [python,str(source/'scripts/evaluate_log_rain_flow.py'),
                           '--inference-dirs',*[m['inference_dir'] for m in plan['models']],
                           '--labels',*[m['label'] for m in plan['models']],
                           '--arrays-dir',plan['dataset_dir'],'--output-dir',plan['evaluation_dir'],
                           '--energy-pairs',str(request['energy_pairs']),'--plot-max-dates',str(request['plot_max_dates'])]
                if request['max_dates']:
                    command += ['--allow-partial']
                logged_command(command,log)
                save(root/'pipeline_status.json',{'state':'completed','completed_at_utc':now(),
                     'report':str(Path(plan['evaluation_dir'])/'report.html'),
                     'comparison':str(Path(plan['evaluation_dir'])/'comparison.csv')})
            else:
                raise ValueError('Unknown stage')
            state.update(state='completed',completed_at_utc=now());save(state_path,state)
        except Exception as error:
            state.update(state='failed',failed_at_utc=now(),error=str(error));save(state_path,state)
            save(root/'pipeline_status.json',{'state':'failed','stage':name,'label':label,'error':str(error)})
            raise


def slurm_graph(plan,args):
    root = Path(plan['output_dir']); source=Path(plan['source_snapshot']); scripts=root/'jobs';scripts.mkdir(exist_ok=True)
    ledger_path=root/'slurm_jobs.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    tasks=[]
    if not plan['request']['skip_training']:
        tasks += [('train',m['label']) for m in plan['models']]
    tasks += [('generate',m['label']) for m in plan['models']]+[('evaluate',None)]
    for name,label in tasks:
        key=(label or 'all')+'_'+name
        command=[plan['python'],str(source/'scripts/run_log_rain_flow_pipeline.py'),
                 '--plan',str(root/'pipeline_plan.json'),'--stage',name]
        if label:command+=['--label',label]
        script=scripts/(key+'.sbatch')
        if any(c.isspace() for c in str(root)):
            raise ValueError('Slurm pipeline paths must not contain whitespace')
        gpu='' if name=='evaluate' else '#SBATCH --gres=gpu:1\n'
        script.write_text(f'''#!/usr/bin/env bash
#SBATCH --job-name=flow_{key}
#SBATCH --partition={args.partition}
#SBATCH --account={args.account}
#SBATCH --qos={args.qos}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time={args.time_limit}
{gpu}#SBATCH --chdir={source}
#SBATCH --output={root}/logs/%x_%j.out
#SBATCH --error={root}/logs/%x_%j.err
set -euo pipefail
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${{TMPDIR:-/tmp}}/flow_pipeline_${{SLURM_JOB_ID}}"
mkdir -p "$MPLCONFIGDIR"
exec {shlex.join(command)}
''')
        subprocess.run(['bash','-n',str(script)],check=True)
        if args.prepare_only:
            continue
        if key in ledger:
            if not ledger[key]['job_id'].isdigit():
                raise RuntimeError('Review the stored unexpected Slurm receipt before retrying')
            print(f"[skip submitted] {key}: {ledger[key]['job_id']}",flush=True);continue
        deps=[]
        if name=='generate':
            if plan['request']['skip_training']:
                if plan['request']['after_training']:
                    i=next(i for i,m in enumerate(plan['models']) if m['label']==label)
                    deps=[str(plan['request']['after_training'][i])]
            else:
                deps=[ledger[label+'_train']['job_id']]
        elif name=='evaluate':
            deps=[ledger[m['label']+'_generate']['job_id'] for m in plan['models']]
        submission=['sbatch','--parsable']
        if deps:submission+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
        response=subprocess.run([*submission,str(script)],check=True,capture_output=True,text=True)
        receipt=response.stdout.strip();job_id=receipt.split(';')[0]
        # Keep the raw receipt even on an unexpected response, preventing blind retry.
        ledger[key]={'job_id':job_id,'receipt':receipt,'dependencies':deps,'submitted_at_utc':now()}
        save(ledger_path,ledger)
        if not job_id.isdigit():raise RuntimeError('Unexpected Slurm receipt: '+receipt)
        print(f'[submitted] {key}: {job_id}; afterok={deps}',flush=True)
    save(root/'pipeline_status.json',{'state':'prepared' if args.prepare_only else 'submitted',
                                     'report_when_complete':str(Path(plan['evaluation_dir'])/'report.html')})
    print('Prepared scripts: '+str(scripts) if args.prepare_only else 'Slurm dependency graph submitted',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs',type=Path,nargs='+',default=[ROOT/'configs/log_flow_wrf_global.json',ROOT/'configs/log_flow_uninformative.json'])
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--skip-training',action='store_true')
    parser.add_argument('--after-training',type=int,nargs='+')
    parser.add_argument('--slurm',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--dataset-dir',type=Path)
    parser.add_argument('--samples',type=int,default=1000)
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--max-dates',type=int,default=0,help='Positive values are partial CPU-compatible smoke tests')
    parser.add_argument('--energy-pairs',type=int,default=50000)
    parser.add_argument('--plot-max-dates',type=int,default=0,help='0 saves maps for every date')
    parser.add_argument('--partition',default='defq');parser.add_argument('--account',default='basic_iss')
    parser.add_argument('--qos',default='basic_qos');parser.add_argument('--time-limit',default='1-00:00:00')
    parser.add_argument('--plan',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--stage',choices=('train','generate','evaluate'),help=argparse.SUPPRESS)
    parser.add_argument('--label',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.stage:
        if not args.plan:parser.error('--stage requires --plan')
        stage(json.loads(args.plan.read_text()),args.stage,args.label);return
    if not args.output_dir:parser.error('--output-dir is required')
    if min(args.samples,args.steps,args.chunk,args.energy_pairs)<1 or args.samples<2 or min(args.max_dates,args.plot_max_dates)<0:
        parser.error('At least two members and positive sampler/pair settings required')
    if args.prepare_only and not args.slurm:parser.error('--prepare-only requires --slurm')
    if args.after_training and (not args.skip_training or not args.slurm or min(args.after_training)<1):
        parser.error('--after-training requires --skip-training --slurm and positive Job IDs')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'.pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=prepare(args)
        (args.output_dir/'logs').mkdir(exist_ok=True)
        if args.slurm:slurm_graph(plan,args);return
        for model in plan['models']:
            if not args.skip_training:stage(plan,'train',model['label'])
            stage(plan,'generate',model['label'])
        stage(plan,'evaluate')
        print('Results: '+str(Path(plan['evaluation_dir'])/'report.html'))


if __name__=='__main__':
    main()
