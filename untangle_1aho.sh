#!/bin/tcsh -f
# Wrapper to run Untangler on 1AHO varconf structure.
# Requires CCP4 env (for converge_refmac.com on PATH) and pytorch python.
#
# Usage: ./untangle_1aho.sh [--pdb 1aho/varconf_opt6.pdb] [--mtz 1aho/refme_minRfree.mtz]
#
# Source your CCP4 setup first (ccp4.setup-csh).  The Python is the active one
# if it has torch, else /programs/pytorch, else $COWCAT_PYTHON (settings.template).

set SCRIPT_DIR = `dirname $0`
set PYTORCH_PYTHON = `sh $SCRIPT_DIR/cowcat_site.sh python`

$PYTORCH_PYTHON $SCRIPT_DIR/run_untangler_1aho.py $argv:q
