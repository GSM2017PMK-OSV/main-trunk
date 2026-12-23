import os

import pytest
from treemap.ntfs import scan_mft


@pytest.mark.skipif(os.name != "nt", reason="NTFS MFT only on Windows")
def test_scan_c_drive_smoke():
    # требует прав администратора; если нет — пропускаем
    try:
        root = scan_mft("\\\\.\\C:", max_depth=2)
    except (PermissionError, OSError):
        pytest.skip("no admin rights or device unavailable")
    assert root.name
    assert root.total_weight() >= 0
