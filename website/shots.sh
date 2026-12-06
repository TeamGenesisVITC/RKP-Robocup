#!/bin/bash
# usage: shots.sh <WxH> <scale> name=section:fraction ...   -> s-<name>.png for each spot, then a contact sheet sheet.png
cd "$(dirname "$0")"
size=$1; scale=$2; shift 2
export FW=${size%x*} FH=${size#*x}
node build-site.mjs "$@" || exit 1
E="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"; D="$(cygpath -m "$PWD")"
names=()
for a in "$@"; do n="${a%%=*}"; names+=("$n"); rm -f "s-$n.png"
  "$E" --headless=new --use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist --hide-scrollbars --run-all-compositor-stages-before-draw --virtual-time-budget=14000 --force-device-scale-factor=$scale --screenshot="$D/s-$n.png" --window-size=$FW,$((FH+140)) "file:///$D/f-$n.html" >/dev/null 2>&1 &
done; wait
python -I - $FW $FH $scale "${names[@]}" <<'EOF'
import sys
from PIL import Image
fw,fh,sc=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3])
ims=[Image.open('s-%s.png'%n).convert('RGB').crop((0,0,int(fw*sc),int(fh*sc))) for n in sys.argv[4:]]
cols=min(len(ims),4 if ims[0].width>ims[0].height else 6); tw=1960//cols; th=int(tw*ims[0].height/ims[0].width)
rows=(len(ims)+cols-1)//cols; sheet=Image.new('RGB',(cols*tw,rows*th),'white')
for i,im in enumerate(ims): sheet.paste(im.resize((tw-6,th-6)),((i%cols)*tw+3,(i//cols)*th+3))
sheet.save('sheet.png'); print(sheet.size)
EOF
