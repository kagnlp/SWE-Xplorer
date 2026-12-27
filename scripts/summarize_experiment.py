"""Summarize latest task trajectories, keeping separate run IDs separate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(directory):
    groups = defaultdict(list)
    for path in sorted(Path(directory).glob('*/*.traj.json')):
        if '.reproduction.' in path.name:
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        info = data.get('info', {})
        groups[info.get('experiment', {}).get('run_id') or 'legacy'].append(info)
    report = {'scope': 'latest fixer trajectory per task; grouped by run ID', 'runs': {}}
    for run_id, infos in groups.items():
        wall_times = [i.get('experiment', {}).get('wall_time_seconds') for i in infos
                      if isinstance(i.get('experiment', {}).get('wall_time_seconds'), (int, float))]
        entry = {'tasks': len(infos), 'exit_statuses': dict(Counter(i.get('exit_status') for i in infos)),
                 'mean_wall_seconds': sum(wall_times)/len(wall_times) if wall_times else None,
                 'tasks_with_wall_time': len(wall_times),
                 'models': {}}
        for field in ['model_stats', 'reward_model_stats']:
            stats = [i.get(field) or {} for i in infos]
            telemetry = [s.get('telemetry') or {} for s in stats]
            known_cache = [t for t in telemetry if t.get('cache_read_input_tokens') is not None]
            cache_total = sum(t['cache_read_input_tokens'] for t in known_cache)
            cache_input = sum(t.get('input_tokens_with_cache_reporting', 0) for t in known_cache)
            entry['models'][field] = {
                'total_recorded_api_cost': sum(s.get('instance_cost') or 0 for s in stats),
                'total_recorded_calls': sum(s.get('api_calls') or 0 for s in stats),
                'mean_input_tokens': sum(s.get('input_tokens') or 0 for s in stats)/len(stats),
                'mean_output_tokens': sum(s.get('output_tokens') or 0 for s in stats)/len(stats),
                'known_cached_input_tokens': cache_total if known_cache else None,
                'input_tokens_with_cache_reporting': cache_input if known_cache else None,
                'cache_hit_rate_on_reported_input': cache_total/cache_input if cache_input else None,
                'tasks_with_complete_cache_reporting': sum(bool(t.get('cache_reporting_complete')) for t in telemetry),
            }
        report['runs'][run_id] = entry
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(summarize(args.directory), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text)
