import pytest

from cisreg.data.phase11_bam import read_identity, scan_bam


def test_shareseq_name_decoding_preserves_all_four_barcode_parts():
    name = "instrument:flowcell:1_R1.06,R2.37,R3.03,P1.55_ACGTACGTAC"
    assert read_identity(name) == ("R1.06.R2.37.R3.03.P1.55", "ACGTACGTAC")
    assert read_identity("SRR10428407.1234") == (None, None)
    assert read_identity(name + "_other") == (None, None)


def test_protected_recount_is_rejected_before_opening_any_input():
    with pytest.raises(PermissionError):
        scan_bam(None, None, None, partition="test")
