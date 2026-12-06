// ---- set dressing: a university robotics lab
{const cg=new T.ConeGeometry(.075,.22,24),bg=new T.CylinderGeometry(.032,.047,.045,24),om=std('#FF8A3D',{roughness:.5}),wm=std('#F3EEFF'),dm=std('#1A0B36');
 [[.45,-1.9],[1.35,.0],[.1,2.7],[-1.4,2.55]].forEach(([x,z])=>{const g=add(new T.Group());g.position.set(x,0,z);
  box(.19,.02,.19,dm,0,.01,0,g);const c=add(new T.Mesh(cg,om),g);c.position.y=.13;c.castShadow=true;const b=add(new T.Mesh(bg,wm),g);b.position.y=.125});
 const pm=std('#14082B',{metalness:.6,roughness:.4}),glow=flat('#D8B4FE'),wood=std('#4A3878',{roughness:.8}),white=std('#EDE9FE',{roughness:.5}),vio=std('#6D28D9',{roughness:.5});
 const grp=(x,z,ry)=>{const g=add(new T.Group());g.position.set(x,0,z);g.rotation.y=ry;return g};
 const cyl=(r,h,m,x,y,z,p,rx=0,rz=0,seg=20)=>{const c=add(new T.Mesh(new T.CylinderGeometry(r,r,h,seg),m),p);c.position.set(x,y,z);c.rotation.set(rx,0,rz);c.castShadow=c.receiveShadow=true;return c};
 const screen=(cv,w,h,x,y,z,p,rx=0)=>{const t=new T.CanvasTexture(cv);t.encoding=T.sRGBEncoding;const m=add(new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:t,toneMapped:false})),p);m.position.set(x,y,z);m.rotation.x=rx;return m};
 const mkc=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};
 [[-3.6,-1.6,.75],[3.7,-1.4,-.8]].forEach(([x,z,ry])=>{const g=grp(x,z,ry);cyl(.018,1.7,pm,0,.85,0,g);box(.5,.03,.5,pm,0,.015,0,g);box(.09,1.25,.05,pm,0,1.75,-.03,g);box(.045,1.15,.03,glow,0,1.75,.01,g).castShadow=false});
 // whiteboard with the team's working notes
 {const g=grp(-2.5,-4.4,.35),c=mkc(1024,640),w=c.getContext('2d');w.fillStyle='#F7F4FF';w.fillRect(0,0,1024,640);w.lineWidth=5;w.lineCap='round';
  w.strokeStyle=w.fillStyle='#D12B55';w.font='italic 600 42px "Segoe Print","Comic Sans MS",cursive';
  w.fillText('BTS7960 → wheels',60,84);w.fillText('12V  5–7A',650,96);w.fillText('buck  5V / 3A',640,300);
  w.strokeRect(70,130,210,110);w.fillText('IR x16',100,200);w.strokeRect(390,130,170,110);w.fillText('MCU',425,200);w.strokeRect(670,130,230,110);w.fillText('N20 x2',700,200);
  w.beginPath();w.moveTo(280,185);w.lineTo(390,185);w.moveTo(560,185);w.lineTo(670,185);w.stroke();
  w.strokeStyle=w.fillStyle='#2E1065';w.fillText('u = Kp·e + Ki∫e + Kd·de/dt',60,370);w.fillText('☐ Meshmerize    ☐ Shaastra',60,470);w.fillText('RoboCup@Home 2027',60,570);
  w.beginPath();w.moveTo(640,560);w.bezierCurveTo(700,400,830,620,950,440);w.stroke();w.beginPath();w.arc(640,560,12,0,7);w.fill();
  box(2.0,1.26,.04,pm,0,1.38,0,g);screen(c,1.9,1.16,0,1.38,.022,g);cyl(.02,1.0,pm,-.85,.5,0,g);cyl(.02,1.0,pm,.85,.5,0,g);box(.1,.03,.5,pm,-.85,.015,0,g);box(.1,.03,.5,pm,.85,.015,0,g);box(1.9,.03,.07,pm,0,.76,.05,g)}
 // workbench: laptop, oscilloscope, 3D printer, soldering station
 {const g=grp(2.35,-2.7,-.38);box(1.9,.05,.75,wood,0,.83,0,g);[[-.9,-.33],[.9,-.33],[-.9,.33],[.9,.33]].forEach(([x,z])=>box(.05,.8,.05,pm,x,.4,z,g));box(1.8,.03,.6,pm,0,.25,0,g);
  box(.34,.018,.24,pm,-.62,.865,.1,g);const lc=mkc(160,100),l=lc.getContext('2d');l.fillStyle='#1A0B36';l.fillRect(0,0,160,100);l.fillStyle='#A78BFA';for(let i=0;i<9;i++)l.fillRect(10+(i%3)*6,10+i*9,40+(i*37%70),4);
  const ls=add(new T.Group(),g);ls.position.set(-.62,.874,-.02);ls.rotation.x=-.3;box(.34,.23,.012,pm,0,.115,0,ls);screen(lc,.31,.2,0,.115,.008,ls);
  const sc=mkc(128,96),s=sc.getContext('2d');s.fillStyle='#06140E';s.fillRect(0,0,128,96);s.strokeStyle='#123524';for(let i=1;i<8;i++){s.beginPath();s.moveTo(i*16,0);s.lineTo(i*16,96);s.moveTo(0,i*12);s.lineTo(128,i*12);s.stroke()}
  s.strokeStyle='#2EE08A';s.lineWidth=2.5;s.beginPath();for(let x=0;x<=128;x+=2)s.lineTo(x,48-28*Math.sin(x/9)*Math.exp(-x/160));s.stroke();
  box(.32,.2,.2,white,-.12,.955,-.12,g);screen(sc,.17,.13,-.17,.965,-.018,g);[0,1,2].forEach(i=>cyl(.014,.02,pm,.0,.91+i*.045,-.015,g,Math.PI/2));
  const pr=add(new T.Group(),g);pr.position.set(.52,.855,-.05);box(.4,.04,.4,pm,0,.02,0,pr);[[-.18,-.18],[.18,-.18],[-.18,.18],[.18,.18]].forEach(([x,z])=>box(.022,.46,.022,pm,x,.27,z,pr));
  box(.4,.022,.022,pm,0,.5,-.18,pr);box(.4,.022,.022,pm,0,.5,.18,pr);box(.022,.022,.4,pm,-.18,.5,0,pr);box(.022,.022,.4,pm,.18,.5,0,pr);box(.28,.01,.28,white,0,.075,0,pr);box(.4,.02,.03,pm,0,.3,0,pr);box(.05,.06,.05,vio,.04,.28,.02,pr);
  cyl(.045,.11,vio,.02,.135,0,pr,0,0,6);cyl(.1,.055,om,0,.6,-.18,pr,Math.PI/2);cyl(.035,.06,pm,0,.6,-.18,pr,Math.PI/2);
  box(.12,.09,.14,pm,.86,.9,.2,g);cyl(.008,.2,white,.8,.93,.26,g,0,-.9,8);box(.16,.06,.11,vio,-.3,.885,.24,g);box(.16,.06,.11,om,-.12,.885,.24,g);
  cyl(.17,.03,pm,-.1,.5,.75,g);cyl(.02,.5,pm,-.1,.25,.75,g);cyl(.16,.02,pm,-.1,.01,.75,g)}
 // parts shelf at the back
 {const g=grp(.6,-5.9,0);[-1.15,1.15].forEach(x=>box(.05,1.9,.42,pm,x,.95,0,g));[0,1,2,3].forEach(i=>box(2.3,.03,.42,pm,0,.2+i*.52,0,g));
  const sp=[vio,om,white,std('#2EE08A'),vio,white];[0,1,2].forEach(r=>[0,1,2,3,4].forEach(k=>{const x=-.9+k*.45,y=.215+r*.52;if((r+k)%2)cyl(.13,.07,sp[(r*2+k)%6],x,y+.13,0,g,Math.PI/2);else box(.3,.2,.3,(r+k)%4?pm:vio,x,y+.1,0,g)}))}
 // tool chest
 {const g=grp(-3.4,-.3,.35);box(.62,.78,.44,vio,0,.47,0,g);[0,1,2,3].forEach(i=>{box(.56,.015,.01,pm,0,.2+i*.18,.225,g);box(.2,.02,.02,white,0,.27+i*.18,.23,g)});[[-.26,-.17],[.26,-.17],[-.26,.17],[.26,.17]].forEach(([x,z])=>cyl(.04,.04,pm,x,.04,z,g,0,Math.PI/2))}
 const cv=document.createElement('canvas');cv.width=2048;cv.height=512;const cx=cv.getContext('2d'),tmp=document.createElement('canvas');tmp.width=2048;tmp.height=512;const tx=tmp.getContext('2d');
 tx.fillStyle='#fff';tx.font='800 430px Archivo, Arial, sans-serif';tx.textAlign='center';tx.textBaseline='middle';tx.fillText('GENESIS',1024,275,2000);
 const d=tx.getImageData(0,0,2048,512).data,B4=[0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5],q=8;cx.fillStyle='#3F1D8A';
 for(let y=0;y<512;y+=q)for(let x=0;x<2048;x+=q)if(d[((y+4)*2048+x+4)*4+3]>128&&(1.08-y/512*.95)>(B4[(y/q%4)*4+x/q%4]+.5)/16)cx.fillRect(x,y,q,q);
 const t=new T.CanvasTexture(cv);t.encoding=T.sRGBEncoding;t.magFilter=T.NearestFilter;
 const m=add(new T.Mesh(new T.PlaneGeometry(10.4,2.6),new T.MeshBasicMaterial({map:t,transparent:true,toneMapped:false,depthWrite:false})));m.position.set(0,2.35,-9);m.renderOrder=-8}

