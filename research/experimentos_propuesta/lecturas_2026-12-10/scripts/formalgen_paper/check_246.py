import math

def quad(f,a,b,n=20000):
    hh=(b-a)/n; s=f(a)+f(b)
    for i in range(1,n):
        s+= (4 if i%2 else 2)*f(a+i*hh)
    return (s*hh/3,0)

# SI p.2-3 reference design
Q11,Q12,Q22,Q66 = 20.37,1.222,4.073,2.888  # GPa
Em,num,Vo = 1.5,0.3,0.5
ri,rw,ro = 0.020,0.030,0.040
def Qbar(c):
    s=math.sqrt(max(0,1-c*c))
    q11=Q11*c**4+2*(Q12+2*Q66)*s*s*c*c+Q22*s**4
    q22=Q11*s**4+2*(Q12+2*Q66)*s*s*c*c+Q22*c**4
    q12=(Q11+Q22-4*Q66)*s*s*c*c+Q12*(s**4+c**4)
    return q11,q22,q12
for name,c in [("D 53.13",0.6),("A 0",1.0)]:
    q11,q22,q12=Qbar(c)
    print(name,"Qbar11=%.4f Qbar22=%.4f Qbar12=%.4f  nu_m*Qbar22=%.4f"%(q11,q22,q12,num*q22))
def EL(c):
    q11,q22,q12=Qbar(c); return q11-num**2*q22
def Eo(c): return Em+Vo*(EL(c)-Em)
def Ewall_exact(V,c):
    # general A11 - A12^2/A22 with mixing
    q11,q22,q12=Qbar(c)
    M11=Em/(1-num**2); M12=num*Em/(1-num**2)
    A11=(1-V)*M11+V*q11; A22=(1-V)*M11+V*q22; A12=(1-V)*M12+V*q12
    return A11-A12**2/A22
h=ro-ri
def E_r(r,Ei,Eo_):
    D=Eo_-Ei
    if r<=rw: return Ei+D*(r-ri)**2/((rw-ri)*h)
    return Eo_-D*(ro-r)**2/((ro-rw)*h)
for name,c in [("D",0.6),("A",1.0)]:
    eo=Eo(c)
    print(name,"EL=%.4f Eo=%.4f GPa  Eo_exact(V=Vo)=%.4f"%(EL(c),eo,Ewall_exact(Vo,c)))
res={}
for name,c in [("D",0.6),("A",1.0)]:
    eo=Eo(c)
    J3=quad(lambda r:E_r(r,Em,eo)*1e9*r**3,ri,rw)[0]+quad(lambda r:E_r(r,Em,eo)*1e9*r**3,rw,ro)[0]
    J1=quad(lambda r:E_r(r,Em,eo)*1e9*r,ri,rw)[0]+quad(lambda r:E_r(r,Em,eo)*1e9*r,rw,ro)[0]
    Bg=math.pi*J3; Ebar=2*J1/(ro**2-ri**2); Bh=math.pi/2*(ro**2+ri**2)*J1
    res[name]=Bg
    S=3*Bg/0.8**3/1000
    print(name,"Bg=%.1f N m^2  chi=Bg/Bh=%.4f  Sg(l=800mm,c2=3)=%.2f N/mm"%(Bg,Bg/Bh,S))
print("ratio Bg,A/Bg,D = %.4f"%(res["A"]/res["D"]))
print("EL ratio = %.4f ; Eo ratio = %.4f"%(EL(1)/EL(0.6), Eo(1)/Eo(0.6)))
