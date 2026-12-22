"""Copy the 12 exact S8 verification traces from an authorized prepared tree."""
import argparse
from pathlib import Path
from reproduce_s8 import HERE, read, safe, checked, copy, need

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--destination", required=True, type=Path)
    args=p.parse_args()
    src,dst=args.source.resolve(),args.destination.resolve()
    repo=HERE.parent.parent
    need(src.is_dir() and not dst.exists() and dst.parent.is_dir(),
         "Source must exist; destination must be a new directory")
    need(all(x != dst and x not in dst.parents and dst not in x.parents for x in (src,repo)),
         "Keep the verification layer outside the source tree and repository")
    refs=read(HERE/"s8_manifest.json")["extra_verification"]
    need(len(refs)==12,"Unexpected reference count")
    for row in refs:
        checked(safe(src,row["path"]),row["sha256"])
    dst.mkdir()
    for row in refs:
        copy(safe(src,row["path"]),safe(dst,row["path"]),row["sha256"])
    print("S8_EXTRA_VERIFICATION_LAYER_READY: 12/12")
    print(dst)

if __name__=="__main__":
    main()
