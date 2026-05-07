import os
import sys
import time
import subprocess
import argparse
import json
import csv
from datetime import datetime

SUPPORTED_METHOD_CONFIG = {
    'unilora': ['unilora', 'True'],
    'vera': ['vera', 'True'],
    'vblora': ['vblora', 'True'],
    'abba': ['abba', 'True'],
    'fourierft': ['fourierft', 'True'],
    'adalora': ['adalora', 'True'],
    'qlora': ['qlora', 'True'],
    'lora': ['lora', 'True'],
    'adapter': ['adapter', 'True'],
    'adaptformer': ['adaptformer', 'True'],
    'full_tuning': ['full_tuning', 'True'],
    'linear_probe': ['init_head', 'linear_probe'],
    'bias_tuning': ['bias_tuning', 'True'],
    'vpt_shallow': ['vpt_shallow', 'True'],
    'vpt_deep': ['vpt_deep', 'True'],
    'mask': ['mask', 'True'],
    'ln_tuning': ['ln_tuning', 'True'],
    'qlora_lora': ['qlora', 'True', 'lora', 'True'],
    'qlora_vblora': ['qlora', 'True', 'vblora', 'True'],
    'qlora_vera': ['qlora', 'True', 'vera', 'True'],
    'qlora_abba': ['qlora', 'True', 'abba', 'True'],
    'qlora_fourierft': ['qlora', 'True', 'fourierft', 'True'],
}


def parse_args():
    parser = argparse.ArgumentParser(description="Batch experiment runner for LIFT")

    # Train-mode options
    parser.add_argument('--methods', nargs='+', default=[],
                        help='PEFT methods to run in train mode')
    parser.add_argument('--baselines', nargs='+', default=[],
                        help='Baseline methods to run in train mode')

    # Shared options
    parser.add_argument('--datasets', nargs='+', default=['imagenet_lt', 'places_lt'],
                        help='Datasets to run')
    parser.add_argument('--lr', nargs='+', type=float, default=[0.01],
                        help='Learning rate list (train mode)')
    parser.add_argument('--epochs', nargs='+', type=int, default=[10],
                        help='Epoch list (train mode)')
    parser.add_argument('--batch_size', nargs='+', type=int, default=[128],
                        help='Batch size list (train mode)')
    parser.add_argument('--eval_epochs', nargs='+', type=int, default=[],
                        help='Intermediate eval epochs (train mode)')
    parser.add_argument('--freeze_layers', nargs='+', type=int, default=[0],
                        help='Frozen layer counts')

    parser.add_argument('--output_dir', default='./output',
                        help='Output root directory')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU id')
    parser.add_argument('--model', default='clip_vit_b16',
                        help='Model config name')
    parser.add_argument('--root', default='',
                        help='Default dataset root')

    # New mode
    parser.add_argument('--experiment_mode', type=str, default='train',
                        choices=['train', 'aletheia_probe_only'],
                        help='train: normal PEFT training; aletheia_probe_only: only run Aletheia layer selection')

    # Probe-only options
    parser.add_argument('--aletheia_top_pct', nargs='+', type=float, default=[75],
                        help='Top percentage for Aletheia layer selection')
    parser.add_argument('--loss_types', nargs='+', default=['LA'],
                        help='Loss type list for probe-only mode, e.g. LA CE')
    parser.add_argument('--aletheia_probe_batches', type=int, default=5,
                        help='Probe batches for Aletheia')
    parser.add_argument('--aletheia_chunk_size', type=int, default=8,
                        help='Chunk size for Aletheia probe')

    return parser.parse_args()


def get_dataset_config_name(dataset):
    dataset_mapping = {
        'cifar-100-ir100': 'cifar100_ir100',
        'cifar-100-ir50': 'cifar100_ir50',
        'cifar-100-ir10': 'cifar100_ir10',
        'cifar-100': 'cifar100',
        'imagenet-lt': 'imagenet_lt',
        'places-lt': 'places_lt',
        'inat2018': 'inat2018',
    }
    return dataset_mapping.get(dataset.lower(), dataset.lower().replace('-', '_'))


def get_dataset_root(dataset, default_root):
    dataset_lower = dataset.lower()

    if 'cifar' in dataset_lower:
        if 'imagenet' in default_root.lower():
            return '/root/autodl-tmp/LIFT/data/'
        return default_root

    if 'imagenet' in dataset_lower:
        return '/root/autodl-tmp/LIFT/datasets/ImageNet_LT/'
    if 'places' in dataset_lower:
        return '/root/autodl-tmp/LIFT/datasets/Places_LT/'
    if 'inat' in dataset_lower:
        return '/root/autodl-tmp/LIFT/datasets/iNaturalist18/'

    return default_root


def get_method_config(method):
    method = method.lower()
    return SUPPORTED_METHOD_CONFIG.get(method, [])


def _validate_methods(methods):
    unsupported = [m for m in methods if m.lower() not in SUPPORTED_METHOD_CONFIG]
    if unsupported:
        supported = ", ".join(sorted(SUPPORTED_METHOD_CONFIG.keys()))
        raise ValueError(
            f"Unsupported methods: {unsupported}. Supported methods are: {supported}"
        )

def generate_experiments(args):
    experiments = []

    if args.experiment_mode == 'aletheia_probe_only':
        for dataset in args.datasets:
            for top_pct in args.aletheia_top_pct:
                for loss_type in args.loss_types:
                    for freeze_layers in args.freeze_layers:
                        experiments.append({
                            'mode': 'aletheia_probe_only',
                            'dataset': dataset,
                            'method': 'aletheia_probe_only',
                            'model': args.model,
                            'gpu': args.gpu,
                            'loss_type': loss_type,
                            'top_pct': top_pct,
                            'freeze_layers': freeze_layers,
                            'timestamp': datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
                        })
        return experiments

    # train mode
    all_methods = []
    all_methods.extend(args.methods)
    all_methods.extend(args.baselines)

    for dataset in args.datasets:
        for method in all_methods:
            for lr in args.lr:
                for epochs in args.epochs:
                    for batch_size in args.batch_size:
                        for freeze_layers in args.freeze_layers:
                            experiments.append({
                                'mode': 'train',
                                'dataset': dataset,
                                'method': method,
                                'lr': lr,
                                'epochs': epochs,
                                'batch_size': batch_size,
                                'freeze_layers': freeze_layers,
                                'eval_epochs': args.eval_epochs,
                                'model': args.model,
                                'gpu': args.gpu,
                                'timestamp': datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
                            })

    return experiments


def _build_run_name(exp):
    if exp['mode'] == 'aletheia_probe_only':
        return (
            f"{exp['dataset']}_{exp['model']}_aletheia_probe_only"
            f"_top{exp['top_pct']}_loss{exp['loss_type']}"
            f"_freeze{exp.get('freeze_layers', 0)}_{exp['timestamp']}"
        )

    return (
        f"{exp['dataset']}_{exp['model']}_{exp['method']}"
        f"_freeze{exp.get('freeze_layers', 0)}"
        f"_lr{exp['lr']}_epochs{exp['epochs']}_{exp['timestamp']}"
    )


def run_experiment(exp, batch_output_dir, args):
    cmd = [
        sys.executable, 'main.py',
        '--data', get_dataset_config_name(exp['dataset']),
        '--model', exp['model']
    ]

    run_name = _build_run_name(exp)
    exp_output_dir = os.path.join(batch_output_dir, run_name)
    cfg_output_rel = os.path.relpath(exp_output_dir, args.project_output_root).replace("\\", "/")

    # Shared runtime opts
    common_opts = [
        'gpu', str(exp['gpu']),
        'seed', '0',
        'freeze_layers', str(exp.get('freeze_layers', 0)),
        'output_dir', cfg_output_rel,
    ]
    dataset_root = get_dataset_root(exp['dataset'], args.root)
    if dataset_root:
        common_opts.extend(['root', dataset_root])

    if exp['mode'] == 'aletheia_probe_only':
        cmd.extend([
            'aletheia', 'True',
            'aletheia_probe_only', 'True',
            'aletheia_top_pct', str(exp['top_pct']),
            'aletheia_probe_batches', str(args.aletheia_probe_batches),
            'aletheia_chunk_size', str(args.aletheia_chunk_size),
            'loss_type', str(exp['loss_type']),
        ])
        cmd.extend(common_opts)
        # keep deterministic but no actual training
        cmd.extend(['num_epochs', '1'])
    else:
        method_config = get_method_config(exp['method'])
        cmd.extend(method_config)
        cmd.extend([
            'lr', str(exp['lr']),
            'num_epochs', str(exp['epochs']),
            'batch_size', str(exp['batch_size']),
        ])
        cmd.extend(common_opts)

    print(f"\n{'='*80}")
    print(f"Run: {exp['mode']} | dataset={exp['dataset']} | model={exp['model']}")
    if exp['mode'] == 'aletheia_probe_only':
        print(f"Config: top_pct={exp['top_pct']}, loss={exp['loss_type']}, freeze_layers={exp.get('freeze_layers', 0)}")
    else:
        print(f"Config: method={exp['method']}, lr={exp['lr']}, epochs={exp['epochs']}, batch={exp['batch_size']}, freeze_layers={exp.get('freeze_layers', 0)}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*80}")

    start_time = time.time()
    try:
        env = os.environ.copy()
        env['OMP_NUM_THREADS'] = '8'
        result = subprocess.run(
            cmd,
            cwd=args.project_root,
            capture_output=True,
            text=True,
            timeout=3600 * 5,
            env=env,
        )
        elapsed = time.time() - start_time

        os.makedirs(exp_output_dir, exist_ok=True)

        # Save run config and logs no matter success/failure
        with open(os.path.join(exp_output_dir, 'experiment_config.json'), 'w', encoding='utf-8') as f:
            json.dump(exp, f, indent=2, ensure_ascii=False)
        with open(os.path.join(exp_output_dir, 'run_output.log'), 'w', encoding='utf-8') as f:
            f.write("STDOUT:\n" + result.stdout + "\n\nSTDERR:\n" + result.stderr)

        if result.returncode == 0:
            print(f"Experiment completed in {elapsed:.2f}s")
            return exp_output_dir

        print(f"Experiment failed: return code {result.returncode}")
        print(result.stderr)
        return None

    except subprocess.TimeoutExpired:
        print("Experiment timeout after 5 hours")
        return None
    except Exception as e:
        print(f"Experiment error: {e}")
        return None


def generate_train_csv_summary(results, output_dir):
    csv_path = os.path.join(output_dir, 'results_summary.csv')
    if not results:
        print("No train-mode results to summarize")
        return

    fieldnames = [
        'method', 'dataset', 'lr', 'epochs', 'batch_size',
        'train_time', 'test_time',
        'peak_memory_train_gb', 'peak_memory_test_gb',
        'accuracy', 'many_acc', 'med_acc', 'few_acc', 'macro_f1',
        'total_params', 'tuned_params', 'tuned_percentage',
        'output_dir'
    ]

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            config = result['config']
            metrics = result['metrics']
            row = {
                'method': config.get('method', ''),
                'dataset': config.get('dataset', ''),
                'lr': config.get('lr', ''),
                'epochs': config.get('epochs', ''),
                'batch_size': config.get('batch_size', ''),
                'train_time': metrics.get('train', {}).get('time_formatted', ''),
                'test_time': metrics.get('test', {}).get('time_formatted', ''),
                'peak_memory_train_gb': metrics.get('memory', {}).get('train', {}).get('max_allocated_gb', ''),
                'peak_memory_test_gb': metrics.get('memory', {}).get('test', {}).get('max_allocated_gb', ''),
                'accuracy': metrics.get('test', {}).get('accuracy', ''),
                'many_acc': metrics.get('test', {}).get('many_acc', ''),
                'med_acc': metrics.get('test', {}).get('med_acc', ''),
                'few_acc': metrics.get('test', {}).get('few_acc', ''),
                'macro_f1': metrics.get('test', {}).get('macro_f1', ''),
                'total_params': metrics.get('params', {}).get('total', ''),
                'tuned_params': metrics.get('params', {}).get('tuned', ''),
                'tuned_percentage': metrics.get('params', {}).get('tuned_percentage', ''),
                'output_dir': result.get('output_dir', ''),
            }
            writer.writerow(row)

    print(f"Train summary CSV generated: {csv_path}")


def generate_probe_csv_summary(results, output_dir):
    csv_path = os.path.join(output_dir, 'probe_summary.csv')
    if not results:
        print("No probe-mode results to summarize")
        return

    fieldnames = [
        'dataset', 'model', 'loss_type', 'top_pct', 'freeze_layers',
        'total_layers', 'selected_count', 'selected_ratio', 'selected_layers', 'output_dir'
    ]

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            config = result['config']
            summary = result['probe_summary']
            row = {
                'dataset': config.get('dataset', ''),
                'model': config.get('model', ''),
                'loss_type': config.get('loss_type', ''),
                'top_pct': config.get('top_pct', ''),
                'freeze_layers': config.get('freeze_layers', ''),
                'total_layers': summary.get('total_layers', ''),
                'selected_count': summary.get('selected_count', ''),
                'selected_ratio': summary.get('selected_ratio', ''),
                'selected_layers': json.dumps(summary.get('selected_layers', []), ensure_ascii=False),
                'output_dir': result.get('output_dir', ''),
            }
            writer.writerow(row)

    print(f"Probe summary CSV generated: {csv_path}")


def main():
    args = parse_args()
    args.project_root = os.path.dirname(os.path.abspath(__file__))
    args.project_output_root = os.path.join(args.project_root, 'output')

    print("Arguments:")
    print(f"  mode: {args.experiment_mode}")
    print(f"  methods: {args.methods}")
    print(f"  baselines: {args.baselines}")
    print(f"  datasets: {args.datasets}")
    print(f"  lr: {args.lr}")
    print(f"  epochs: {args.epochs}")
    print(f"  batch_size: {args.batch_size}")
    print(f"  freeze_layers: {args.freeze_layers}")
    print(f"  output_dir: {args.output_dir}")
    print(f"  gpu: {args.gpu}")
    print(f"  model: {args.model}")
    print(f"  root: {args.root}")
    if args.experiment_mode == 'aletheia_probe_only':
        print(f"  aletheia_top_pct: {args.aletheia_top_pct}")
        print(f"  loss_types: {args.loss_types}")
        print(f"  aletheia_probe_batches: {args.aletheia_probe_batches}")
        print(f"  aletheia_chunk_size: {args.aletheia_chunk_size}")

    all_methods = []
    all_methods.extend(args.methods)
    all_methods.extend(args.baselines)
    _validate_methods(all_methods)

    if os.path.isabs(args.output_dir):
        raise ValueError("--output_dir must be a relative path under project ./output.")

    output_subdir = args.output_dir.strip().replace("\\", "/")
    if output_subdir.startswith("./"):
        output_subdir = output_subdir[2:]
    if output_subdir in ["output", "output/"]:
        output_subdir = ""
    elif output_subdir.startswith("output/"):
        output_subdir = output_subdir[len("output/"):]
    if output_subdir in ["", "."]:
        output_parent = args.project_output_root
    else:
        output_parent = os.path.join(args.project_output_root, output_subdir)

    batch_dir = os.path.join(output_parent, f"batch_experiments_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
    os.makedirs(batch_dir, exist_ok=True)

    print("\nBatch experiments started")
    print(f"Output dir: {batch_dir}")

    experiments = generate_experiments(args)
    print(f"Generated {len(experiments)} experiment configs")

    with open(os.path.join(batch_dir, 'experiments.json'), 'w', encoding='utf-8') as f:
        json.dump(experiments, f, indent=2, ensure_ascii=False)

    results = []
    total = len(experiments)
    for i, exp in enumerate(experiments, 1):
        print(f"\n[{i}/{total}] running...")
        exp_output_dir = run_experiment(exp, batch_dir, args)

        if exp_output_dir:
            if exp['mode'] == 'aletheia_probe_only':
                summary_path = os.path.join(exp_output_dir, 'aletheia_probe_summary.json')
                if os.path.exists(summary_path):
                    try:
                        with open(summary_path, 'r', encoding='utf-8') as f:
                            summary = json.load(f)
                        results.append({
                            'config': exp,
                            'output_dir': exp_output_dir,
                            'probe_summary': summary,
                        })
                    except Exception as e:
                        print(f"Failed to read probe summary: {e}")
            else:
                metrics_path = os.path.join(exp_output_dir, 'metrics.json')
                if os.path.exists(metrics_path):
                    try:
                        with open(metrics_path, 'r', encoding='utf-8') as f:
                            metrics = json.load(f)
                        results.append({
                            'config': exp,
                            'output_dir': exp_output_dir,
                            'metrics': metrics,
                        })
                    except Exception as e:
                        print(f"Failed to read metrics.json: {e}")

        if i < total:
            print("Waiting 30 seconds before next experiment...")
            time.sleep(30)

    with open(os.path.join(batch_dir, 'results_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if args.experiment_mode == 'aletheia_probe_only':
        generate_probe_csv_summary(results, batch_dir)
    else:
        generate_train_csv_summary(results, batch_dir)

    print("\n" + "=" * 80)
    print("Batch experiments finished")
    print(f"Total: {total}")
    print(f"Succeeded with summary artifacts: {len(results)}")
    print(f"Output dir: {batch_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
