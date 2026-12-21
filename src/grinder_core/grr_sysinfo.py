import json
import os
from pathlib import Path
import platform
from typing import Annotated

import cpuinfo
import GPUtil
import psutil
import typer

app = typer.Typer(
    add_completion=False,
    help="Export System info to JSON.",
)


# Source - https://stackoverflow.com/a/4537886
# Posted by tzot, modified by community. See post 'Timeline' for change history
# Retrieved 2026-12-21, License - CC BY-SA 3.0
def get_mount_point(pathname):
    "Get the mount point of the filesystem containing pathname"
    pathname= os.path.normcase(os.path.realpath(pathname))
    parent_device= path_device= os.stat(pathname).st_dev
    while parent_device == path_device:
        mount_point= pathname
        pathname= os.path.dirname(pathname)
        if pathname == mount_point: break
        parent_device= os.stat(pathname).st_dev
    return mount_point

def get_mounted_device(pathname):
    "Get the device mounted at pathname"
    # uses "/proc/mounts"
    pathname= os.path.normcase(pathname) # might be unnecessary here
    try:
        with open("/proc/mounts", "r") as ifp:
            for line in ifp:
                fields= line.rstrip('\n').split()
                # note that line above assumes that
                # no mount points contain whitespace
                if fields[1] == pathname:
                    return fields[0]
    except EnvironmentError:
        pass
    return None # explicit

def get_fs_freespace(pathname):
    "Get the free space of the filesystem containing pathname"
    stat= os.statvfs(pathname)
    # use f_bfree for superuser, or f_bavail if filesystem
    # has reserved space for superuser
    return stat.f_bfree*stat.f_bsize


# From https://blog.dataengineerthings.org/printing-your-machines-specifications-with-python-3dbac403df9d
# Modified by jctav
def get_machine_specs():
    info = {}
    # Operating System
    info["os"] = f"{platform.system()} {platform.release()}"
    info["hostname"] = platform.node()
    info["version"] =  platform.version()
    info["architecture"] = platform.architecture()[0]

    # Slurm Information
    # TODO: See https://github.com/geoalgo/slurmpilot.git
    info["slurm"] = {}
    info["slurm"]["job_id"] = os.environ.get("SLURM_JOB_ID", None)
    info["slurm"]["job_name"] = os.environ.get("SLURM_JOB_NAME", None)
    info["slurm"]["job_node"] = os.environ.get("SLURM_JOB_NODELIST", None)
    info["slurm"]["job_partition"] = os.environ.get("SLURM_JOB_PARTITION", None)
    info["slurm"]["job_cpus_per_node"] = os.environ.get("SLURM_CPUS_ON_NODE", None)
    info["slurm"]["job_nodes"] = os.environ.get("SLURM_JOB_NUM_NODES", None)
    info["slurm"]["job_nodelist"] = os.environ.get("SLURM_JOB_NODELIST", None)

    # CPU Information
    cpu = cpuinfo.get_cpu_info()
    info["cpu"] = {}
    info["cpu"]["processor"] = cpu['brand_raw']
    info["cpu"]["percentage"] = psutil.cpu_percent(interval=1, percpu=True)
    info["cpu"]["cores"] = psutil.cpu_count(logical=False)
    info["cpu"]["threads"] = psutil.cpu_count(logical=True)
    info["cpu"]["max_frequency"] = psutil.cpu_freq().max
    # Memory Information
    virtual_memory = psutil.virtual_memory()
    info["memory"] = {}
    info["memory"]["total"] = virtual_memory.total
    info["memory"]["available"] = virtual_memory.available

    # Disk Information
    disk_usage = psutil.disk_usage('/')
    info["disk"] = {}
    info["disk"]["total_gb"] = round(disk_usage.total  / (1024 ** 3), 2)
    info["disk"]["used_gb"] = round(disk_usage.used / (1024 ** 3), 2)
    info["disk"]["free_gb"] = round(disk_usage.free / (1024 ** 3), 2)

    # GPU Information (if available)
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        print("GPU Information:")
        info["gpu"] = []
        for gpu in gpus:
            gpu_info = {}
            gpu_info["name"] = gpu.name
            gpu_info["memory_total"] = gpu.memoryTotal
            gpu_info["memory_free"] = gpu.memoryFree
            gpu_info["memory_used"] = gpu.memoryUsed
            info["gpu"].append(gpu_info)
    except ImportError:
        print("GPU Information: GPUtil not installed. Install it using `pip install gputil`.\n")

    # Python Information
    info["python"] = {}
    info["python"]["version"] = platform.python_version()
    info["python"]["compiler"] = platform.python_compiler()

    return json.dumps(info, indent=2)

    

@app.command()
def main(
    output: Annotated[
        Path,
        typer.Option(
            "-o",
            "--output",
            help="Output JSON file path.",
        ),
    ] = Path("sysinfo.json"),
    indent: Annotated[
        int,
        typer.Option(
            "--indent",
            min=0,
            max=4,
            help="JSON indentation level.",
        ),
    ] = 2,
) -> None:
    """Extract system information to JSON."""
    data = get_machine_specs()
    # Save File
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    typer.echo(
        f"Wrote {output} with machine specifications in JSON format."
    )

if __name__ == "__main__":
    app()
    # print(get_mount_point(os.getcwd()))
    # print(get_mounted_device(os.getcwd()))
    # print(get_fs_freespace(os.getcwd()))