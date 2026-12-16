import sys
from importlib.metadata import entry_points

def main():
    if len(sys.argv) < 2:
        print("Usage: grinder <subcommand> [args]")
        sys.exit(1)

    subcommand = sys.argv[1]
    
    # Discover all registered subcommands under group "grinder.commands"
    eps = entry_points(group="grinder.commands")
    registered = {ep.name: ep for ep in eps}

    if subcommand not in registered:
        print(f"Unknown subcommand '{subcommand}'. Installed options: {list(registered.keys())}")
        sys.exit(1)

    # Load and call the target subcommand function, passing remaining CLI arguments
    command_fn = registered[subcommand].load()
    sys.argv = [f"grinder {subcommand}"] + sys.argv[2:]
    command_fn()