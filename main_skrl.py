"""Six-policy Chairman IPPO via skrl: training, checkpoint evaluation and video.

python main_skrl.py chairman_skrl/train environment.num_envs=2 --no-headless
python main_skrl.py chairman_skrl/big_train distributed.num_gpus=2
python main_skrl.py chairman_skrl/eval evaluation.model_directory=outputs/chairman_skrl/RUN
python main_skrl.py chairman_skrl/video evaluation.model_directory=outputs/chairman_skrl/RUN video.checkpoint=checkpoint_000000102400.pt
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', default='chairman_skrl/video')
    parser.add_argument('overrides', nargs='*', help='Strict YAML key=value overrides')
    parser.add_argument('--headless', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--print-config', action='store_true')
    args = parser.parse_args()
    overrides = list(args.overrides)
    if args.headless is not None:
        overrides.append(f'environment.headless={str(args.headless).lower()}')
    from policy.skrl.run import load_config, run
    config = load_config(args.config, overrides)
    if args.print_config:
        import yaml
        print(yaml.safe_dump(config, sort_keys=False))
        return
    if 'distributed' in config and int(os.environ.get('WORLD_SIZE', '1')) == 1:
        from policy.skrl.distributed import launch

        try:
            raise SystemExit(launch(args.config, overrides, config['distributed']['num_gpus']))
        except ValueError as exc:
            parser.error(str(exc))
    if 'distributed' in config:
        from torch.distributed.elastic.multiprocessing.errors import record

        record(run)(config)
    else:
        run(config)


if __name__ == '__main__':
    main()
