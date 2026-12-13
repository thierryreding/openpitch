# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line tools: thin click wrappers over openpitch.core."""

import click

from openpitch import __version__
from openpitch.cli.area import area_cmd
from openpitch.cli.bench import bench_decode_cmd
from openpitch.cli.camera import camera_cmd
from openpitch.cli.carry import carry_cmd
from openpitch.cli.clip import clip_cmd
from openpitch.cli.compare import compare_cmd
from openpitch.cli.data import data_cmd
from openpitch.cli.detect import detect_cmd
from openpitch.cli.evaluate import eval_cmd
from openpitch.cli.follow import follow_cmd
from openpitch.cli.footage import footage_cmd
from openpitch.cli.join import join_cmd
from openpitch.cli.motion import motion_cmd
from openpitch.cli.pack import pack_cmd, unpack_cmd
from openpitch.cli.pitch import pitch_cmd
from openpitch.cli.probe import probe_cmd
from openpitch.cli.proxy import proxy_cmd
from openpitch.cli.recode import recode_cmd
from openpitch.cli.shape import shape_cmd
from openpitch.cli.stitch import stitch_cmd
from openpitch.cli.sync import sync_cmd
from openpitch.cli.teams import teams_cmd
from openpitch.cli.track import track_cmd
from openpitch.cli.train import train_cmd
from openpitch.cli.upload import upload_cmd
from openpitch.cli.view import view_cmd
from openpitch.cli.whistles import whistles_cmd


@click.group()
@click.version_option(__version__, prog_name="openpitch")
def main() -> None:
    """OpenPitch command line tools."""


main.add_command(probe_cmd)
main.add_command(bench_decode_cmd)
main.add_command(recode_cmd)
main.add_command(clip_cmd)
main.add_command(detect_cmd)
main.add_command(track_cmd)
main.add_command(eval_cmd)
main.add_command(train_cmd)
main.add_command(motion_cmd)
main.add_command(area_cmd)
main.add_command(pitch_cmd)
main.add_command(proxy_cmd)
main.add_command(camera_cmd)
main.add_command(upload_cmd)
main.add_command(pack_cmd)
main.add_command(unpack_cmd)
main.add_command(whistles_cmd)
main.add_command(sync_cmd)
main.add_command(stitch_cmd)
main.add_command(carry_cmd)
main.add_command(footage_cmd)
main.add_command(compare_cmd)
main.add_command(join_cmd)
main.add_command(view_cmd)
main.add_command(follow_cmd)
main.add_command(data_cmd)
main.add_command(teams_cmd)
main.add_command(shape_cmd)
