// Moist air thermodynamics for the cooling tower solver (SI units).
// Conserved variables: Hm (moist enthalpy, J per kg of moist air, zero at 0 degC dry) and qt (total water, kg/kg).
// Local saturation adjustment gives T, vapour qv and liquid ql from (Hm, qt, p).
#ifndef moist_H
#define moist_H

#include "scalar.H"

namespace Foam
{
namespace moist
{
    const scalar cpd = 1005.0;      // dry air
    const scalar cpv = 1860.0;      // water vapour
    const scalar cpl = 4186.0;      // liquid water
    const scalar L0 = 2.501e6;      // latent heat at 0 degC
    const scalar Rd = 287.05;       // dry air gas constant
    const scalar epsM = 0.622;      // Mw / Md
    const scalar Tzero = 273.15;

    // saturation specific humidity over water (Sonntag / Magnus), T in K, p in Pa
    inline scalar qsat(const scalar T, const scalar p)
    {
        const scalar Tc = min(max(T - Tzero, -40.0), 60.0);
        const scalar es = min(611.2*exp(17.62*Tc/(243.12 + Tc)), 0.5*p);
        return epsM*es/(p - (1.0 - epsM)*es);
    }

    // moist enthalpy for given state
    inline scalar enthalpy(const scalar T, const scalar qt, const scalar qv)
    {
        const scalar Tc = T - Tzero;
        return ((1.0 - qt)*cpd + qv*cpv + (qt - qv)*cpl)*Tc + qv*L0;
    }

    // T, qv, ql from (Hm, qt, p); Tguess starts the Newton iteration
    inline void adjust
    (
        const scalar Hm, const scalar qtIn, const scalar p, const scalar Tguess,
        scalar& T, scalar& qv, scalar& ql
    )
    {
        const scalar qt = max(qtIn, 0.0);
        // unsaturated solution
        const scalar Tu = Tzero + (Hm - qt*L0)/((1.0 - qt)*cpd + qt*cpv);
        if (qt <= qsat(Tu, p))
        {
            T = Tu; qv = qt; ql = 0.0;
            return;
        }
        // saturated: enthalpy(T, qt, qsat(T)) = Hm, monotonic in T, Newton with a numerical slope
        scalar Tn = min(max(Tguess, Tu - 40.0), Tu);
        scalar lo = Tu - 60.0, hi = Tu;     // saturated solution is warmer than... bracket below Tu
        // condensation heats the air: the saturated T is above Tu, bracket [Tu, Tu + 60]
        lo = Tu; hi = Tu + 60.0;
        Tn = min(max(Tguess, lo), hi);
        for (int it = 0; it < 40; ++it)
        {
            const scalar f = enthalpy(Tn, qt, min(qsat(Tn, p), qt)) - Hm;
            if (f > 0) { hi = Tn; } else { lo = Tn; }
            const scalar dT = 0.05;
            const scalar f2 = enthalpy(Tn + dT, qt, min(qsat(Tn + dT, p), qt)) - Hm;
            scalar Tnew = Tn - f*dT/max(f2 - f, 1e-3);
            if (Tnew <= lo || Tnew >= hi) Tnew = 0.5*(lo + hi);
            if (mag(Tnew - Tn) < 1e-5) { Tn = Tnew; break; }
            Tn = Tnew;
        }
        T = Tn;
        qv = min(qsat(T, p), qt);
        ql = qt - qv;
    }
}
}
#endif
