#!/usr/bin/env bash
# Fetch and prepare the external datasets of the QNN evaluation program.
#
# Raw files go to RAW_DIR (default artifacts/qnn-datasets/raw, ~1.4 GB) and are
# verified against pinned SHA-256 digests; prep_datasets.py then writes the
# small text tables the benchmark worker reads to PREPARED_DIR (~20 MB).
# Neither directory is tracked by git.
#
# Sources and terms (cite the papers when publishing results):
#   MD17        sgdml.org / quantum-machine.org; Chmiela et al., Sci. Adv. 2017
#   QM9         gdb9.sdf via the DeepChem mirror; Ramakrishnan et al., Sci. Data 2014 (CC0)
#   BROAD       github.com/dlaidig/broad; Laidig et al., Data 2021 (CC BY 4.0)
#   ModelNet10  3dvision.princeton.edu; Wu et al., CVPR 2015 (research use)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW_DIR="${RAW_DIR:-$ROOT_DIR/artifacts/qnn-datasets/raw}"
PREPARED_DIR="${PREPARED_DIR:-$ROOT_DIR/artifacts/qnn-datasets/prepared}"

MD17_URL="http://www.quantum-machine.org/gdml/data/npz"
BROAD_URL="https://raw.githubusercontent.com/dlaidig/broad/main/data_mat"

# name | sha256 | url
FILES="
md17_ethanol.npz|cfb7dbace0401f375556d2cc4802217bb5fa13db991d090f0a78c5277dcdbd8a|$MD17_URL/md17_ethanol.npz
md17_aspirin.npz|af4ce531bf8cf07610c0bd876cb5b321f3c301d2365720967d98d45e1db1f748|$MD17_URL/md17_aspirin.npz
md17_malonaldehyde.npz|42563daf9cdb84079bb9c44657a17316a87382ca848ab63a62bfd704cf14f48d|$MD17_URL/md17_malonaldehyde.npz
md17_uracil.npz|0d63a762cb48bd2fdbe2cbd126973c5fc6a28959188c5d1bf100ac0642e0f506|$MD17_URL/md17_uracil.npz
gdb9.tar.gz|45255048ac6d83ea4b923ecdf7d6fb6dc62bfec5e80fbc5bcfd93a62157a31db|https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/gdb9.tar.gz
broad_01_undisturbed_slow_rotation_A.mat|ad2cec0390a279953084e1de12dfd8d542af55e4ea187e68e8ebb7c316ecb96b|$BROAD_URL/01_undisturbed_slow_rotation_A.mat
broad_02_undisturbed_slow_rotation_B.mat|2ab69f86aab5fcc018399068baaabc725bb4b53862aefbef70eaf0256da1930a|$BROAD_URL/02_undisturbed_slow_rotation_B.mat
broad_03_undisturbed_slow_rotation_C.mat|8edaa587044d5d6d06a73785f482c66d44ad1eb7b0d50aa2949f238999a14c79|$BROAD_URL/03_undisturbed_slow_rotation_C.mat
broad_06_undisturbed_fast_rotation_A.mat|61cb32774b40c33d16a172dbe06503b4a3cb0b2d3e9b8eae0df66c313506a8e2|$BROAD_URL/06_undisturbed_fast_rotation_A.mat
broad_07_undisturbed_fast_rotation_B.mat|bc1ed36ec3f8d279a3b81078d229549fd4c55ed8338e42c3bd83ab89146096b5|$BROAD_URL/07_undisturbed_fast_rotation_B.mat
ModelNet10.zip|9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51|http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip
"

digest_of() {
	sha256sum "$1" | cut -d' ' -f1
}

mkdir -p "$RAW_DIR"
while IFS='|' read -r name digest url; do
	[[ -z "$name" ]] && continue
	target="$RAW_DIR/$name"
	if [[ -f "$target" && "$(digest_of "$target")" == "$digest" ]]; then
		echo "[fetch] ok       $name"
		continue
	fi
	echo "[fetch] download $name"
	curl -fL --retry 3 -o "$target.part" "$url"
	if [[ "$(digest_of "$target.part")" != "$digest" ]]; then
		echo "ERROR: SHA-256 mismatch for $name (expected $digest); the upstream file changed." >&2
		exit 1
	fi
	mv "$target.part" "$target"
done <<< "$FILES"

python3 "$ROOT_DIR/scripts/benchqnneval/prep_datasets.py" --raw-dir "$RAW_DIR" --out-dir "$PREPARED_DIR"
echo "[fetch] prepared tables in $PREPARED_DIR"
