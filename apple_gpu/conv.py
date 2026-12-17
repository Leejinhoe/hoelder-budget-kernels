# npz -> raw files for m1 (standard library only):  conv.py x1_tables.npz x2_ref.npz D_1.7B.npz outdir
import sys,zipfile,io,struct,ast,os
def arr(z,n):
    b=z.read(n+".npy"); k=struct.unpack("<H",b[8:10])[0] if b[6]==1 else struct.unpack("<I",b[8:12])[0]; o=10 if b[6]==1 else 12; h=ast.literal_eval(b[o:o+k].decode()); return h,b[o+k:]
t,r,d,o=sys.argv[1:]; z=zipfile.ZipFile(t)
for n,f in(("rsqrt","rsqrt.i8"),("silu","silu.u16")): open(f"{o}/{f}","wb").write(arr(z,n)[1])
h,b=arr(zipfile.ZipFile(r),"ids"); assert h["descr"]=="<i4"; open(f"{o}/ids.i32","wb").write(b)
z=zipfile.ZipFile(d); [open(f"{o}/D/{n[:-4]}","wb").write(arr(z,n[:-4])[1]) for n in z.namelist()]; print(len(os.listdir(o+"/D")),h)
