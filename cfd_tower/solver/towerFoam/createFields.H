Info<< "Reading thermophysical properties\n" << endl;

autoPtr<rhoThermo> pThermo(rhoThermo::New(mesh));
rhoThermo& thermo = pThermo();
thermo.validate(args.executable(), "h", "e");

volScalarField& p = thermo.p();
volScalarField& T = thermo.T();

Info<< "Reading field U\n" << endl;
volVectorField U
(
    IOobject("U", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

Info<< "Reading moisture fields qt (total water) and Hm (moist enthalpy)\n" << endl;
volScalarField qt
(
    IOobject("qt", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);
volScalarField Hm
(
    IOobject("Hm", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);
volScalarField qv
(
    IOobject("qv", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    qt
);
volScalarField ql
(
    IOobject("ql", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar(dimless, 0)
);

const dimensionedScalar Rd("Rd", dimensionSet(0, 2, -2, -1, 0), moist::Rd);

// saturation adjustment of T, qv, ql from Hm, qt, p (cells and boundary faces)
auto adjustAll = [&]()
{
    forAll(T, i)
    {
        scalar Ti, qvi, qli;
        moist::adjust(Hm[i], qt[i], p[i], T[i], Ti, qvi, qli);
        T[i] = Ti; qv[i] = qvi; ql[i] = qli;
    }
    forAll(T.boundaryField(), patchi)
    {
        fvPatchScalarField& Tp = T.boundaryFieldRef()[patchi];
        fvPatchScalarField& qvp = qv.boundaryFieldRef()[patchi];
        fvPatchScalarField& qlp = ql.boundaryFieldRef()[patchi];
        const fvPatchScalarField& Hp = Hm.boundaryField()[patchi];
        const fvPatchScalarField& qtp = qt.boundaryField()[patchi];
        const fvPatchScalarField& pp = p.boundaryField()[patchi];
        forAll(Tp, i)
        {
            scalar Ti, qvi, qli;
            moist::adjust(Hp[i], qtp[i], pp[i], Tp[i], Ti, qvi, qli);
            Tp[i] = Ti; qvp[i] = qvi; qlp[i] = qli;
        }
    }
};

#include "readGravitationalAcceleration.H"
#include "readhRef.H"
#include "gh.H"

adjustAll();

volScalarField rho
(
    IOobject("rho", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
    p/(Rd*T*(1.0 + 0.608*qv - ql))
);

#include "compressibleCreatePhi.H"

Info<< "Creating turbulence model\n" << endl;
autoPtr<compressible::turbulenceModel> turbulence
(
    compressible::turbulenceModel::New(rho, U, phi, thermo)
);

Info<< "Reading field p_rgh\n" << endl;
volScalarField p_rgh
(
    IOobject("p_rgh", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

// Force p_rgh to be consistent with p
p_rgh = p - rho*gh;

label pRefCell = 0;
scalar pRefValue = 0.0;
setRefCell(p, p_rgh, simple.dict(), pRefCell, pRefValue);

mesh.setFluxRequired(p_rgh.name());

// heat and vapour sources of the fill zones (constant/towerProperties)
IOdictionary towerDict
(
    IOobject("towerProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE)
);
const dictionary& zonesDict = towerDict.subDict("zones");
const wordList zoneNames(zonesDict.toc());
const scalar rampIterations = towerDict.get<scalar>("rampIterations");
List<labelList> zoneCells(zoneNames.size());
scalarList zoneHeat(zoneNames.size()), zoneVapor(zoneNames.size());
forAll(zoneNames, zi)
{
    const label id = mesh.cellZones().findZoneID(zoneNames[zi]);
    if (id < 0) FatalErrorInFunction << "cell zone " << zoneNames[zi] << " not found" << exit(FatalError);
    zoneCells[zi] = mesh.cellZones()[id];
    zoneHeat[zi] = zonesDict.subDict(zoneNames[zi]).get<scalar>("heat");
    zoneVapor[zi] = zonesDict.subDict(zoneNames[zi]).get<scalar>("vapor");
}
volScalarField SHm
(
    IOobject("SHm", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
    mesh, dimensionedScalar(dimensionSet(1, -1, -3, 0, 0), 0)
);
volScalarField Sqt
(
    IOobject("Sqt", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
    mesh, dimensionedScalar(dimensionSet(1, -3, -1, 0, 0), 0)
);

#include "createMRF.H"

const dimensionedScalar rhoMax("rhoMax", dimDensity, GREAT, simple.dict());
const dimensionedScalar rhoMin("rhoMin", dimDensity, Zero, simple.dict());

#include "createFvOptions.H"
