import os
import shutil
from time import time as ttime

import torch


def my_save(fea, path):
    """Save a torch object via a local temporary file that works without Unicode path support."""
    dir = os.path.dirname(path)
    name = os.path.basename(path)
    tmp_path = "%s%s.pth" % (ttime(), os.getpid())
    torch.save(fea, tmp_path)
    shutil.move(tmp_path, "%s/%s" % (dir, name))
