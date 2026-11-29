{
    // Fill sources: the duty of each zone is distributed in proportion to the local upward air mass flux, so every
    // air parcel crossing the zone gains the same enthalpy and water (parcels that barely move are not overheated).
    SHm = dimensionedScalar(SHm.dimensions(), 0);
    Sqt = dimensionedScalar(Sqt.dimensions(), 0);
    const scalar ramp = min(1.0, runTime.value()/rampIterations);
    forAll(zoneNames, zi)
    {
        const labelList& cells = zoneCells[zi];
        scalar norm = 0;
        for (const label c : cells) norm += max(rho[c]*U[c].z(), 0.0)*mesh.V()[c];
        reduce(norm, sumOp<scalar>());
        scalar vol = 0;
        for (const label c : cells) vol += mesh.V()[c];
        reduce(vol, sumOp<scalar>());
        const bool uniform = norm < SMALL;
        for (const label c : cells)
        {
            const scalar a = uniform ? 1.0/vol : max(rho[c]*U[c].z(), 0.0)/norm;
            SHm[c] = ramp*zoneHeat[zi]*a;
            Sqt[c] = ramp*zoneVapor[zi]*a;
        }
    }

    // moist enthalpy (conserved through condensation) with the duty of the fill as source
    fvScalarMatrix HmEqn
    (
        fvm::div(phi, Hm)
      + fvc::div(phi, volScalarField("K", 0.5*magSqr(U)))
      - fvm::laplacian(turbulence->alphaEff(), Hm)
     ==
        rho*(U&g)
      + SHm
      + fvOptions(rho, Hm)
    );

    HmEqn.relax();
    fvOptions.constrain(HmEqn);
    HmEqn.solve();
    fvOptions.correct(Hm);

    // total water, same diffusivity as the enthalpy (turbulent Schmidt = Prandtl number)
    fvScalarMatrix qtEqn
    (
        fvm::div(phi, qt)
      - fvm::laplacian(turbulence->alphaEff(), qt)
     ==
        Sqt
      + fvOptions(rho, qt)
    );

    qtEqn.relax();
    fvOptions.constrain(qtEqn);
    qtEqn.solve();
    fvOptions.correct(qt);
    qt = max(qt, dimensionedScalar(dimless, 0));

    adjustAll();
}
