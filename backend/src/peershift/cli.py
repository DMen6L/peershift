"""Command line entry point."""
import argparse
from importlib import import_module
from .simulation import Config, run


def main():
    parser = argparse.ArgumentParser(prog='peershift')
    commands = parser.add_subparsers(dest='command', required=True)
    dashboard = commands.add_parser('dashboard', help='Configure and launch small MPI experiments locally')
    dashboard.add_argument('--port', type=int, default=8000)
    dashboard.add_argument('--output-root', help='Directory for dashboard job artifacts')
    for name, help_text in (
        ('simulate', None),
        ('train', None),
        ('mpi-demo', 'Exchange known models across MPI ranks without training'),
        ('mpi-collaborate', 'Discover, select and merge peer models across MPI ranks; no training'),
        ('mpi-train', 'Train MNIST clients across MPI ranks using configured peer selection'),
    ):
        command = commands.add_parser(name, **({'help': help_text} if help_text else {}))
        command.add_argument('--config', required=True)
        command.add_argument('--output', required=True)
        if name in ('train', 'mpi-train'):
            command.add_argument('--download', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'dashboard':
            from .dashboard import serve
            if not 1 <= args.port <= 65535:
                parser.error('Port must be between 1 and 65535')
            serve(args.port, args.output_root)
        elif args.command == "mpi-train":
            try:
                from .mpi_training import run_mpi_training
                import_module('mpi4py.MPI')
                import_module('torchvision')
            except (ImportError, RuntimeError) as error:
                parser.error(f"MPI training requires MPI and: uv sync --project backend --extra learning --extra mpi ({error})")
            run_mpi_training(args.config, args.output, download=args.download)
        elif args.command in ("mpi-demo", "mpi-collaborate"):
            try:
                if args.command == 'mpi-demo':
                    from .mpi_demo import run_demo as runner
                else:
                    from .mpi_collaboration import run_collaboration as runner
                import_module('mpi4py.MPI')
            except (ImportError, RuntimeError) as error:
                parser.error(f"MPI requires a compatible MPI runtime and: uv sync --project backend --extra mpi ({error})")
            runner(args.config, args.output)
        elif args.command == "train":
            try:
                from .training import TrainingConfig, run_training
            except ImportError:
                parser.error("Install learning dependencies: uv sync --project backend --extra learning")
            run_training(TrainingConfig.load(args.config), args.output, download=args.download)
        else:
            run(Config.load(args.config), args.output)
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        parser.error(str(error))
