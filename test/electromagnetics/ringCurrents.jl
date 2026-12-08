@testitem "Electric ring current" setup = [Setup, BEASTSetup, Impedance] begin

    @testset "Incident fields" begin

        ex = electricRingCurrent(; frequency=f, center=SVector(0.0, 0.0, 2.0), radius=0.5)

        # define an observation point
        point_cart = [SVector(4.0, 2.0, 3.2), SVector(0.2, 0.1, 2.3)]

        EF = field(ex, ElectricField(point_cart))
        HF = field(ex, MagneticField(point_cart))
        FF = field(ex, FarField(point_cart))

        # rather poor test: values are checked against values determined by this package
        #                   only to see whether future changes result in the same values
        @test FF[1][1] ≈ 7.942044920729696 - 3.1030988210509873im
        @test FF[1][2] ≈ -15.88408984145939 + 6.206197642101974im
        @test FF[1][3] ≈ 0.0 + 0.0im

        @test EF[1][1] ≈ 7.942044920729696 - 3.1030988210509873im
        @test EF[1][2] ≈ -15.88408984145939 + 6.206197642101974im
        @test EF[1][3] ≈ 0.0 + 0.0im

        @test HF[1][1] ≈ 0.01019515697859331 - 0.00628333403389956im
        @test HF[1][2] ≈ 0.0050975784892966555 - 0.003141667016949781im
        @test HF[1][3] ≈ -0.04525565726450052 + 0.017077464855190773im
    end

    @testset "Scattered fields" begin

        @testset "Standard orientation" begin

            ex = electricRingCurrent(; frequency=f, center=SVector(0.0, 0.0, 2.0), radius=0.5)

            # ----- BEAST solution
            𝐸 = ex
            𝑒 = n × 𝐸 × n
            #𝑇 = Maxwell3D.singlelayer(; wavenumber=κ)

            e = assemble(𝑒, RT)
            #T = assemble(𝑇, RT, RT)

            u = T \ e

            EF_MoM = -potential(MWSingleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            HF_MoM = -potential(BEAST.MWDoubleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            FF_MoM = im * f / (2 * c) * potential(MWFarField3D(; gamma=𝑇.gamma), points_cartFF, u, RT)

            # ----- this package
            sp = PECSphere(; radius=spRadius)

            EF = scatteredfield(sp, ex, ElectricField(points_cartNF))
            HF = scatteredfield(sp, ex, MagneticField(points_cartNF)) * c * 𝜇
            FF = scatteredfield(sp, ex, FarField(points_cartFF))

            # ----- compare
            diff_EF = norm.(EF - EF_MoM) ./ maximum(norm.(EF))  # worst case error
            diff_HF = norm.(HF - HF_MoM) ./ maximum(norm.(HF))  # worst case error
            diff_FF = norm.(FF - FF_MoM) ./ maximum(norm.(FF))  # worst case error

            @test maximum(20 * log10.(abs.(diff_EF))) < -24 # dB 
            @test maximum(20 * log10.(abs.(diff_HF))) < -24 # dB
            @test maximum(20 * log10.(abs.(diff_FF))) < -24 # dB
        end

        @testset "General orientation" begin

            ori = normalize(SVector(0.0, -1.0, -1.0))
            ex = electricRingCurrent(; frequency=f, radius=0.5, center=ori * 2, orientation=ori)

            # ----- BEAST solution
            𝐸 = ex
            𝑒 = n × 𝐸 × n
            #𝑇 = Maxwell3D.singlelayer(; wavenumber=κ)

            e = assemble(𝑒, RT)
            #T = assemble(𝑇, RT, RT)

            u = T \ e

            EF_MoM = -potential(MWSingleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            HF_MoM = -potential(BEAST.MWDoubleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            FF_MoM = im * f / (2 * c) * potential(MWFarField3D(; gamma=𝑇.gamma), points_cartFF, u, RT)

            # ----- this package
            sp = PECSphere(; radius=spRadius)

            EF = scatteredfield(sp, ex, ElectricField(points_cartNF))
            HF = scatteredfield(sp, ex, MagneticField(points_cartNF)) * c * 𝜇
            FF = scatteredfield(sp, ex, FarField(points_cartFF))

            # ----- compare
            diff_EF = norm.(EF - EF_MoM) ./ maximum(norm.(EF))  # worst case error
            diff_HF = norm.(HF - HF_MoM) ./ maximum(norm.(HF))  # worst case error
            diff_FF = norm.(FF - FF_MoM) ./ maximum(norm.(FF))  # worst case error

            @test maximum(20 * log10.(abs.(diff_EF))) < -24 # dB 
            @test maximum(20 * log10.(abs.(diff_HF))) < -24 # dB
            @test maximum(20 * log10.(abs.(diff_FF))) < -24 # dB
        end
    end
end


@testitem "Magnetic ring current" setup = [Setup, BEASTSetup, Impedance] begin

    @testset "Incident fields" begin

        ex = magneticRingCurrent(; frequency=f, center=SVector(0.0, 0.0, 2.0), radius=0.5)

        # define an observation point
        point_cart = [SVector(4.0, 2.0, 3.2), SVector(0.2, 0.1, 2.3)]

        EF = field(ex, ElectricField(point_cart))
        HF = field(ex, MagneticField(point_cart))
        FF = field(ex, FarField(point_cart))

        # rather poor test: values are checked against values determined by this package
        #                   only to see whether future changes result in the same values
        @test FF[1][1] ≈ -5.595916238822697e-5 + 2.186424435609382e-5im
        @test FF[1][2] ≈ 0.00011191832477645392 - 4.3728488712187633e-5im
        @test FF[1][3] ≈ 0.0 + 0.0im

        @test EF[1][1] ≈ -0.01019515697859331 + 0.00628333403389956im
        @test EF[1][2] ≈ -0.0050975784892966555 + 0.003141667016949781im
        @test EF[1][3] ≈ 0.04525565726450052 - 0.017077464855190773im

        @test HF[1][1] ≈ 5.595916238822697e-5 - 2.186424435609382e-5im
        @test HF[1][2] ≈ -0.00011191832477645392 + 4.3728488712187633e-5im
        @test HF[1][3] ≈ 0.0 + 0.0im
    end

    @testset "Scattered fields" begin

        @testset "Standard orientation" begin

            ex = magneticRingCurrent(; frequency=f, center=SVector(0.0, 0.0, 2.0), radius=0.5)

            # ----- BEAST solution
            𝐸 = ex
            𝑒 = n × 𝐸 × n
            #𝑇 = Maxwell3D.singlelayer(; wavenumber=κ)

            e = assemble(𝑒, RT)
            #T = assemble(𝑇, RT, RT)

            u = T \ e

            EF_MoM = -potential(MWSingleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            HF_MoM = -potential(BEAST.MWDoubleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            FF_MoM = +im * f / (2 * c) * potential(MWFarField3D(; gamma=𝑇.gamma), points_cartFF, u, RT)

            # ----- this package
            sp = PECSphere(; radius=spRadius)

            EF = scatteredfield(sp, ex, ElectricField(points_cartNF))
            HF = scatteredfield(sp, ex, MagneticField(points_cartNF)) * c * 𝜇
            FF = scatteredfield(sp, ex, FarField(points_cartFF))

            # ----- compare
            diff_EF = norm.(EF - EF_MoM) ./ maximum(norm.(EF))  # worst case error
            diff_HF = norm.(HF - HF_MoM) ./ maximum(norm.(HF))  # worst case error
            diff_FF = norm.(FF - FF_MoM) ./ maximum(norm.(FF))  # worst case error

            @test maximum(20 * log10.(abs.(diff_EF))) < -24 # dB 
            @test maximum(20 * log10.(abs.(diff_HF))) < -24 # dB
            @test maximum(20 * log10.(abs.(diff_FF))) < -24 # dB
        end

        @testset "General orientation" begin

            ori = normalize(SVector(0.0, -1.0, -1.0))
            ex = magneticRingCurrent(; frequency=f, radius=0.5, center=ori * 2, orientation=ori)

            # ----- BEAST solution
            𝐸 = ex
            𝑒 = n × 𝐸 × n
            #𝑇 = Maxwell3D.singlelayer(; wavenumber=κ)

            e = assemble(𝑒, RT)
            #T = assemble(𝑇, RT, RT)

            u = T \ e

            EF_MoM = -potential(MWSingleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            HF_MoM = -potential(BEAST.MWDoubleLayerField3D(; wavenumber=κ), points_cartNF, u, RT)
            FF_MoM = +im * f / (2 * c) * potential(MWFarField3D(; gamma=𝑇.gamma), points_cartFF, u, RT)

            # ----- this package
            sp = PECSphere(; radius=spRadius)

            EF = scatteredfield(sp, ex, ElectricField(points_cartNF))
            HF = scatteredfield(sp, ex, MagneticField(points_cartNF)) * c * 𝜇
            FF = scatteredfield(sp, ex, FarField(points_cartFF))

            # ----- compare
            diff_EF = norm.(EF - EF_MoM) ./ maximum(norm.(EF))  # worst case error
            diff_HF = norm.(HF - HF_MoM) ./ maximum(norm.(HF))  # worst case error
            diff_FF = norm.(FF - FF_MoM) ./ maximum(norm.(FF))  # worst case error

            @test maximum(20 * log10.(abs.(diff_EF))) < -24 # dB 
            @test maximum(20 * log10.(abs.(diff_HF))) < -24 # dB
            @test maximum(20 * log10.(abs.(diff_FF))) < -24 # dB
        end
    end
end


@testitem "Ring currents: dielectric sphere against BEAST" setup = [Setup, BEASTSetup, RingIntegral] begin

    f = 3e7
    ω = 2π * f

    # embedding and filling differ in ε and in μ, so that exchanging them matters
    ε2 = 𝜀 * 1.5
    μ2 = 𝜇 * 1.2

    ε1 = 𝜀 * (3.0 - 0.5im)
    μ1 = 𝜇 * (2.0 - 0.3im)

    k2 = ω * sqrt(ε2 * μ2)
    k1 = ω * sqrt(ε1 * μ1)

    η2 = sqrt(μ2 / ε2)
    η1 = sqrt(μ1 / ε1)

    # ----- the incident fields for BEAST: not taken from this package, so that a wrong sign is not cancelled
    struct RingField{E}
        ex::E
        component::Int # 1: electric field, 2: magnetic field
    end

    (F::RingField)(p) = ringIntegral(F.ex, p)[F.component]

    BEAST.cross(::BEAST.NormalVector, F::RingField) = CrossTraceMW(F)
    BEAST.scalartype(::RingField) = ComplexF64

    # ----- MoM solution via PMCHWT: the matrix is the same for all rings
    𝓣k2 = Maxwell3D.singlelayer(; wavenumber=k2, alpha=(-im * μ2 * ω), beta=1 / (-im * ε2 * ω))
    𝓣k1 = Maxwell3D.singlelayer(; wavenumber=k1, alpha=(-im * μ1 * ω), beta=1 / (-im * ε1 * ω))

    𝓚k2 = Maxwell3D.doublelayer(; wavenumber=k2)
    𝓚k1 = Maxwell3D.doublelayer(; wavenumber=k1)

    Tk2 = Matrix(assemble(𝓣k2, RT, RT))
    Tk1 = Matrix(assemble(𝓣k1, RT, RT))

    K = Matrix(assemble(𝓚k2, RT, RT)) + Matrix(assemble(𝓚k1, RT, RT))

    Z = lu([
        -K (Tk2 + Tk1) ./ η2
        ((1 / η2)^2 .* Tk2 + (1 / η1)^2 .* Tk1) .* η2 K
    ])

    # fields of the surface currents
    radiated(𝓣, j, 𝓚, m, points) =
        potential(MWSingleLayerField3D(𝓣), points, j, RT) .+ potential(BEAST.MWDoubleLayerField3D(𝓚), points, m, RT)

    worstCase(F, F_MoM) = maximum(20 * log10.(norm.(F - F_MoM) ./ maximum(norm.(F)))) # dB

    sp = DielectricSphere(; radius=spRadius, filling=Medium(ε1, μ1))

    @testset "$name, $position" for (name, ring) in (("Electric ring", electricRingCurrent), ("Magnetic ring", magneticRingCurrent)),
        (position, geometry) in ringPositions

        ex = ring(; frequency=f, embedding=Medium(ε2, μ2), amplitude=2.0, geometry...)

        # ----- BEAST solution
        𝐸 = RingField(ex, 1)
        𝐻 = RingField(ex, 2)

        e = Vector(assemble((n × 𝐸) × n, RT))
        h = Vector(assemble((n × 𝐻) × n, RT))

        mj = Z \ [-e; -h .* η2]

        m = mj[1:numfunctions(RT)]
        j = mj[(1 + numfunctions(RT)):end] ./ η2

        EF₂_MoM = radiated(𝓣k2, j, 𝓚k2, -m, points_cartNF)
        EF₁_MoM = radiated(𝓣k1, -j, 𝓚k1, m, points_cartNF_inside)

        HF₂_MoM = radiated(𝓣k2, (1 / η2)^2 .* m, 𝓚k2, j, points_cartNF)
        HF₁_MoM = radiated(𝓣k1, -(1 / η1)^2 .* m, 𝓚k1, -j, points_cartNF_inside)

        FF_MoM =
            -im * k2 / (4π) * (
                potential(MWFarField3D(𝓣k2), points_cartFF, j, RT) .+
                potential(BEAST.MWDoubleLayerFarField3D(𝓚k2), points_cartFF, -m, RT)
            )

        # ----- this package: scattered fields outside, total fields inside
        EF₂ = scatteredfield(sp, ex, ElectricField(points_cartNF))
        HF₂ = scatteredfield(sp, ex, MagneticField(points_cartNF))
        EF₁ = field(sp, ex, ElectricField(points_cartNF_inside))
        HF₁ = field(sp, ex, MagneticField(points_cartNF_inside))
        FF = scatteredfield(sp, ex, FarField(points_cartFF))

        # ----- compare
        @test worstCase(EF₂, EF₂_MoM) < -23 # dB
        @test worstCase(HF₂, HF₂_MoM) < -23 # dB
        @test worstCase(EF₁, EF₁_MoM) < -34 # dB
        @test worstCase(HF₁, HF₁_MoM) < -34 # dB
        @test worstCase(FF, FF_MoM) < -23 # dB
    end
end


@testitem "Ring currents: physical checks" setup = [Setup, RingIntegral] begin

    embedding = Medium(1.5 * 𝜀, 1.2 * 𝜇)
    filling = Medium((3.0 - 0.5im) * 𝜀, (2.0 - 0.3im) * 𝜇)

    pec = PECSphere(; radius=spRadius)
    dielectric = DielectricSphere(; radius=spRadius, filling=filling)

    ω = 2π * f
    normals = vec(points_cartFF)
    origin = SVector(0.0, 0.0, 0.0)

    relativeDifference(F, Fref) = maximum(norm.(F - Fref)) / maximum(norm.(Fref))

    function curl(F, p; h=1e-4)
        d = [(F(p + h * e) - F(p - h * e)) / 2h for e in (SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0), SVector(0.0, 0.0, 1.0))]
        return SVector(d[2][3] - d[3][2], d[3][1] - d[1][3], d[1][2] - d[2][1])
    end

    # both curl equations: they relate the signs of the electric and the magnetic field
    function testMaxwell(fields, points, medium)
        E(p) = fields(ElectricField([p]))[1]
        H(p) = fields(MagneticField([p]))[1]

        @test relativeDifference([curl(E, p) for p in points], [-im * ω * medium.μ * H(p) for p in points]) < 1e-5
        @test relativeDifference([curl(H, p) for p in points], [im * ω * medium.ε * E(p) for p in points]) < 1e-5
    end

    directions = [normalize(SVector(x, y, z)) for x in (-0.7, 0.4) for y in (-0.2, 0.9) for z in (-0.8, 0.5)]

    @testset "$name, $position" for (name, ring) in (("Electric ring", electricRingCurrent), ("Magnetic ring", magneticRingCurrent)),
        (position, geometry) in ringPositions

        ex = ring(; frequency=f, embedding=embedding, amplitude=2.0, geometry...)

        @testset "Incident field" begin
            points = [vec(points_cartNF); vec(points_cartNF_inside); [ex.center]] # including the center of the ring
            reference = [ringIntegral(ex, p) for p in points]

            @test relativeDifference(field(ex, ElectricField(points)), first.(reference)) < 1e-10
            @test relativeDifference(field(ex, MagneticField(points)), last.(reference)) < 1e-10
        end

        # the incident field is the one of the direct integration, so that a wrong sign is not cancelled
        @testset "PEC sphere" begin
            surface = (1 + 1e-9) * spRadius .* normals
            incident = [ringIntegral(ex, p) for p in surface]

            E = scatteredfield(pec, ex, ElectricField(surface)) + first.(incident)
            H = scatteredfield(pec, ex, MagneticField(surface)) + last.(incident)

            @test maximum(norm.(cross.(normals, E))) < 1e-6 * maximum(norm.(first.(incident)))
            @test maximum(abs.(dot.(normals, H))) < 1e-6 * maximum(norm.(last.(incident)))

            testMaxwell(Q -> scatteredfield(pec, ex, Q), 1.2 .* directions, embedding)

            # the total field vanishes inside the sphere, but not outside of it
            for Q in (ElectricField, MagneticField)
                @test maximum(norm.(field(pec, ex, Q(0.5 .* directions)))) == 0
                @test minimum(norm.(field(pec, ex, Q(1.2 .* directions)))) > 0
            end
        end

        @testset "Dielectric sphere" begin

            # continuity at the surface
            for (Q, outer, inner) in ((ElectricField, embedding.ε, filling.ε), (MagneticField, embedding.μ, filling.μ))
                Fo = field(dielectric, ex, Q((1 + 1e-9) * spRadius .* normals))
                Fi = field(dielectric, ex, Q((1 - 1e-9) * spRadius .* normals))

                @test maximum(norm.(cross.(normals, Fo - Fi))) < 1e-6 * maximum(norm.(Fo))
                @test maximum(abs.(dot.(normals, outer * Fo - inner * Fi))) < 1e-6 * abs(inner) * maximum(norm.(Fo))
            end

            testMaxwell(Q -> field(dielectric, ex, Q), 1.2 .* directions, embedding)
            testMaxwell(Q -> field(dielectric, ex, Q), 0.6 .* directions, filling)

            # the center is the limit from all directions
            for (Q, scale) in ((ElectricField, 1.0), (MagneticField, sqrt(embedding.μ / embedding.ε)))
                F₀ = field(dielectric, ex, Q([origin]))[1]
                F = field(dielectric, ex, Q(1e-6 .* directions))
                size₀ =
                    norm(field(dielectric, ex, ElectricField([origin]))[1]) +
                    sqrt(embedding.μ / embedding.ε) * norm(field(dielectric, ex, MagneticField([origin]))[1])

                @test size₀ > 0
                @test scale * maximum(norm.(F .- Ref(F₀))) < 1e-4 * size₀
            end

            # no scattering without a contrast
            same = DielectricSphere(; radius=spRadius, filling=embedding)
            points = [vec(points_cartNF); vec(points_cartNF_inside); [origin]]
            for Q in (ElectricField, MagneticField)
                @test maximum(norm.(scatteredfield(same, ex, Q(points)))) < 1e-12 * maximum(norm.(field(ex, Q(points))))
            end
        end

        @testset "Far field, $(nameof(typeof(sp.boundary)))" for sp in (pec, dielectric)
            k = SphericalScattering.wavenumber(ex)
            r = 1e5

            E = scatteredfield(sp, ex, ElectricField(r .* directions)) .* (r * exp(im * k * r))
            @test relativeDifference(scatteredfield(sp, ex, FarField(directions)), E) < 1e-4
        end
    end
end

@testitem "Ring currents: layered sphere" setup = [Setup, RingIntegral] begin

    embedding = Medium(1.5 * 𝜀, 1.2 * 𝜇)
    background = Medium(complex(embedding.ε), complex(embedding.μ)) # the embedding as a layer (all fillings share one type)

    lossless = Medium((2.0 + 0.0im) * 𝜀, (1.0 + 0.0im) * 𝜇)
    lossy = Medium((3.0 - 0.5im) * 𝜀, (2.0 - 0.3im) * 𝜇)
    active = Medium((4.0 + 0.3im) * 𝜀, (1.5 + 0.1im) * 𝜇)
    dense = Medium((12.0 - 6.0im) * 𝜀, (1.0 + 0.0im) * 𝜇)
    materials = ("lossless" => lossless, "lossy" => lossy, "active" => active, "dense" => dense)

    ω = 2π * f
    normals = vec(points_cartFF)
    origin = SVector(0.0, 0.0, 0.0)
    directions = [normalize(SVector(x, y, z)) for x in (-0.7, 0.4) for y in (-0.2, 0.9) for z in (-0.8, 0.5)]

    # the positions of the other ring tests, and rings whose axis is not the z-axis: along x, oblique, and an oblique one
    # centered in the origin
    oblique = normalize(SVector(1.0, 2.0, -0.5))
    positions = (
        ringPositions...,
        "x-axis" => (; center=SVector(1.8, 0.0, 0.0), orientation=SVector(1.0, 0.0, 0.0), radius=0.6),
        "oblique" => (; center=1.7 * oblique, orientation=oblique, radius=0.7),
        "oblique, around the sphere" => (; center=SVector(0.0, 0.0, 0.0), orientation=oblique, radius=1.5),
    )

    relativeDifference(F, Fref) = maximum(norm.(F - Fref)) / maximum(norm.(Fref))

    function curl(F, p; h=1e-4)
        d = [(F(p + h * e) - F(p - h * e)) / 2h for e in (SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0), SVector(0.0, 0.0, 1.0))]
        return SVector(d[2][3] - d[3][2], d[3][1] - d[1][3], d[1][2] - d[2][1])
    end

    # both curl equations: they relate the signs of the electric and the magnetic field
    function testMaxwell(fields, points, medium)
        E(p) = fields(ElectricField([p]))[1]
        H(p) = fields(MagneticField([p]))[1]

        @test relativeDifference([curl(E, p) for p in points], [-im * ω * medium.μ * H(p) for p in points]) < 1e-5
        @test relativeDifference([curl(H, p) for p in points], [im * ω * medium.ε * E(p) for p in points]) < 1e-5
    end

    # total field: the incident one by the direct integration, so that an error of the series is not cancelled
    totalfield(sp, ex, Q, points) =
        scatteredfield(sp, ex, Q(points)) + (Q == ElectricField ? first : last).([ringIntegral(ex, p) for p in points])

    # tangential components continuous, normal ones weighted by ε (E) and μ (H)
    function testInterface(sp, ex, a, inner, outer)
        for (Q, ℓ) in ((ElectricField, m -> m.ε), (MagneticField, m -> m.μ))
            Fo = totalfield(sp, ex, Q, (1 + 1e-9) * a .* normals)
            Fi = totalfield(sp, ex, Q, (1 - 1e-9) * a .* normals)

            @test maximum(norm.(cross.(normals, Fo - Fi))) < 1e-6 * maximum(norm.(Fo))
            @test maximum(abs.(dot.(normals, ℓ(outer) * Fo - ℓ(inner) * Fi))) < 1e-6 * abs(ℓ(inner)) * maximum(norm.(Fo))
        end
    end

    # ----- power balance
    # quadrature on the unit sphere: Gauss-Legendre in cos ϑ, trapezoidal rule in φ
    function sphereRule(nϑ, nφ)
        x, w = SphericalScattering.gausslegendre(nϑ)
        φs = range(0.0; step=2π / nφ, length=nφ)

        points = [SVector(sqrt(1 - xi^2) * cos(φ), sqrt(1 - xi^2) * sin(φ), xi) for xi in x for φ in φs]
        weights = [wi * 2π / nφ for wi in w for _ in φs]

        return points, weights
    end

    Ω, wΩ = sphereRule(30, 30)

    # points on the wire and current elements I dl, in the +φ direction around the orientation as for `ringIntegral`
    function wire(ex; N=400)
        w = normalize(ex.orientation)
        u = normalize(cross(abs(w[3]) < 0.9 ? SVector(0.0, 0.0, 1.0) : SVector(1.0, 0.0, 0.0), w))
        v = cross(w, u)
        φs = range(0.0; step=2π / N, length=N)

        points = [ex.center + ex.radius * (cos(φ) * u + sin(φ) * v) for φ in φs]
        currents = [ex.amplitude * ex.radius * 2π / N * (cos(φ) * v - sin(φ) * u) for φ in φs]

        return points, currents
    end

    # far field r e^{jkr} E of the ring itself in the direction d
    function ringFarField(ex, d)
        k = SphericalScattering.wavenumber(ex)
        p, Idl = wire(ex)
        phase = exp.(im * k .* dot.(Ref(d), p))

        ex isa ElectricRingCurrent && return -im * ω * ex.embedding.μ / 4π * sum((Idl .- Ref(d) .* dot.(Ref(d), Idl)) .* phase)
        return im * k / 4π * sum(cross.(Ref(d), Idl) .* phase)
    end

    # power delivered by the ring due to the sphere: -½ Re ∮ E_s ⋅ J* dl, or -½ Re ∮ H_s* ⋅ M dl
    function extinguished(sp, ex)
        p, Idl = wire(ex)

        ex isa ElectricRingCurrent && return -real(sum(transpose.(scatteredfield(sp, ex, ElectricField(p))) .* conj.(Idl))) / 2
        return -real(sum(transpose.(conj.(scatteredfield(sp, ex, MagneticField(p)))) .* Idl)) / 2
    end

    # change of the radiated power: 1/(2η) ∫ (|F_i + F_s|² - |F_i|²) dΩ
    function radiatedChange(sp, ex)
        Fi = [ringFarField(ex, d) for d in Ω]
        Fs = scatteredfield(sp, ex, FarField(Ω))

        return sum(wΩ .* (norm.(Fi .+ Fs) .^ 2 .- norm.(Fi) .^ 2)) / (2 * sqrt(ex.embedding.μ / ex.embedding.ε))
    end

    # absorbed power as the inward flux through the surface: -½ Re ∮ (E × H*) ⋅ n dS
    function absorbedFlux(sp, ex)
        a = (1 + 1e-9) * sp.radius
        E = totalfield(sp, ex, ElectricField, a .* Ω)
        H = totalfield(sp, ex, MagneticField, a .* Ω)

        return -a^2 * sum(wΩ .* real.(dot.(Ω, cross.(E, conj.(H))))) / 2
    end

    # absorbed power as the losses in the layers: ω/2 ∫ (-Im ε |E|² - Im μ |H|²) dV
    function absorbedVolume(sp, ex; nr=8)
        radii = SphericalScattering.layerRadii(sp)
        inner = sp isa LayeredSpherePEC ? radii[1:(end - 1)] : [0.0; radii[1:(end - 1)]]
        outer = sp isa LayeredSpherePEC ? radii[2:end] : radii
        x, w = SphericalScattering.gausslegendre(nr)

        P = 0.0
        for (r₁, r₂, m) in zip(inner, outer, SphericalScattering.layerFillings(sp))
            r = (r₂ - r₁) / 2 .* x .+ (r₂ + r₁) / 2
            points = [ri * d for ri in r for d in Ω]
            weights = [(r₂ - r₁) / 2 * wi * ri^2 * wd for (ri, wi) in zip(r, w) for wd in wΩ]

            E = totalfield(sp, ex, ElectricField, points)
            H = totalfield(sp, ex, MagneticField, points)

            P += ω / 2 * sum(weights .* (-imag(m.ε) .* norm.(E) .^ 2 .- imag(m.μ) .* norm.(H) .^ 2))
        end

        return P
    end

    @testset "$name, $position" for (name, ring) in (("Electric ring", electricRingCurrent), ("Magnetic ring", magneticRingCurrent)),
        (position, geometry) in positions

        ex = ring(; frequency=f, embedding=embedding, amplitude=2.0, geometry...)

        @testset "No contrast" begin
            points = [vec(points_cartNF); vec(points_cartNF_inside); [origin]]

            for N in (1, 3)
                same = LayeredSphere(; radii=SVector{N}(range(1 / N, 1.0; length=N)), filling=SVector{N}(fill(background, N)))
                for Q in (ElectricField, MagneticField)
                    @test maximum(norm.(scatteredfield(same, ex, Q(points)))) < 1e-12 * maximum(norm.(field(ex, Q(points))))
                end
                @test maximum(norm.(scatteredfield(same, ex, FarField(directions)))) <
                    1e-12 * maximum(norm.([ringFarField(ex, d) for d in directions]))
            end
        end

        # the series of the PEC and the dielectric sphere stop by their own convergence check: near the plane of the ring,
        # where the odd terms of H_r (of E_r for the magnetic ring) nearly vanish, that is reached at about 1e-8
        @testset "Shells of the embedding: $material" for (material, m) in materials
            points = [5.0 .* directions; 0.3 .* directions; 0.6 .* directions; [SVector(0.0, 0.0, -0.6)]]

            # dielectric core
            layered = LayeredSphere(; radii=SVector(0.5, 0.75, 1.0), filling=SVector(m, background, background))
            sphere = DielectricSphere(; radius=0.5, filling=m)
            for Q in (ElectricField, MagneticField)
                @test relativeDifference(scatteredfield(layered, ex, Q(points)), scatteredfield(sphere, ex, Q(points))) < 1e-7
            end
            @test relativeDifference(
                scatteredfield(layered, ex, FarField(directions)), scatteredfield(sphere, ex, FarField(directions))
            ) < 1e-7

            # PEC core: the shells only
            layeredPEC = LayeredSpherePEC(; radii=SVector(0.5, 0.75, 1.0), filling=SVector(background, background))
            sphere = PECSphere(; radius=0.5)
            points = [5.0 .* directions; 0.6 .* directions; [SVector(0.0, 0.0, -0.6)]]
            for Q in (ElectricField, MagneticField)
                @test relativeDifference(scatteredfield(layeredPEC, ex, Q(points)), scatteredfield(sphere, ex, Q(points))) < 1e-7
            end
            @test relativeDifference(
                scatteredfield(layeredPEC, ex, FarField(directions)), scatteredfield(sphere, ex, FarField(directions))
            ) < 1e-7
        end

        @testset "Number of layers: $material" for (material, m) in materials
            points = [5.0 .* directions; 0.45 .* directions; 0.85 .* directions]

            single = LayeredSphere(; radii=SVector(1.0), filling=SVector(m))
            singlePEC = LayeredSpherePEC(; radii=SVector(0.4, 1.0), filling=SVector(m))
            for N in (2, 4)
                layers = LayeredSphere(; radii=SVector{N}(range(1 / N, 1.0; length=N)), filling=SVector{N}(fill(m, N)))
                layersPEC = LayeredSpherePEC(; radii=SVector{N + 1}(range(0.4, 1.0; length=N + 1)), filling=SVector{N}(fill(m, N)))
                for Q in (ElectricField, MagneticField)
                    @test relativeDifference(scatteredfield(layers, ex, Q(points)), scatteredfield(single, ex, Q(points))) < 1e-12
                    @test relativeDifference(scatteredfield(layersPEC, ex, Q(points)), scatteredfield(singlePEC, ex, Q(points))) <
                        1e-12
                end
            end
        end

        @testset "Dielectric core, 4 layers" begin
            radii = SVector(0.3, 0.55, 0.8, 1.0)
            fillings = SVector(dense, active, lossless, lossy)
            sp = LayeredSphere(; radii=radii, filling=fillings)

            for i in eachindex(radii)
                testInterface(sp, ex, radii[i], fillings[i], i < length(radii) ? fillings[i + 1] : embedding)
            end

            testMaxwell(Q -> field(sp, ex, Q), 1.2 .* directions, embedding)
            for i in eachindex(radii)
                testMaxwell(Q -> field(sp, ex, Q), (radii[i] - 0.1) .* directions, fillings[i])
            end

            # the center is the limit from all directions
            for (Q, scale) in ((ElectricField, 1.0), (MagneticField, sqrt(embedding.μ / embedding.ε)))
                F₀ = field(sp, ex, Q([origin]))[1]
                F = field(sp, ex, Q(1e-6 .* directions))
                size₀ =
                    norm(field(sp, ex, ElectricField([origin]))[1]) +
                    sqrt(embedding.μ / embedding.ε) * norm(field(sp, ex, MagneticField([origin]))[1])

                @test size₀ > 0
                @test scale * maximum(norm.(F .- Ref(F₀))) < 1e-4 * size₀
            end
        end

        @testset "PEC core, 3 shells" begin
            radii = SVector(0.3, 0.55, 0.8, 1.0)
            fillings = SVector(lossy, active, dense)
            sp = LayeredSpherePEC(; radii=radii, filling=fillings)

            # PEC core: tangential E and normal H vanish
            surface = (1 + 1e-9) * radii[1] .* normals
            incident = [ringIntegral(ex, p) for p in surface]
            E = scatteredfield(sp, ex, ElectricField(surface)) + first.(incident)
            H = scatteredfield(sp, ex, MagneticField(surface)) + last.(incident)

            @test maximum(norm.(cross.(normals, E))) < 1e-6 * maximum(norm.(first.(incident)))
            @test maximum(abs.(dot.(normals, H))) < 1e-6 * maximum(norm.(last.(incident)))

            # inside the core the scattered field is zero, as for the PEC sphere
            for Q in (ElectricField, MagneticField)
                @test maximum(norm.(scatteredfield(sp, ex, Q(0.2 .* directions)))) == 0
                @test maximum(norm.(field(sp, ex, Q(0.2 .* directions)))) == 0
            end

            for i in 2:length(radii)
                testInterface(sp, ex, radii[i], fillings[i - 1], i < length(radii) ? fillings[i] : embedding)
            end

            testMaxwell(Q -> field(sp, ex, Q), 1.2 .* directions, embedding)
            for i in 2:length(radii)
                testMaxwell(Q -> field(sp, ex, Q), (radii[i] - 0.1) .* directions, fillings[i - 1])
            end
        end

        @testset "Far field, $(nameof(typeof(sp.boundary.core)))" for sp in (
            LayeredSphere(; radii=SVector(0.5, 1.0), filling=SVector(dense, lossy)),
            LayeredSpherePEC(; radii=SVector(0.5, 1.0), filling=SVector(active)),
        )
            k = SphericalScattering.wavenumber(ex)
            r = 1e5

            E = scatteredfield(sp, ex, ElectricField(r .* directions)) .* (r * exp(im * k * r))
            @test relativeDifference(scatteredfield(sp, ex, FarField(directions)), E) < 1e-4
        end

        # P_ext = ΔP_rad + P_abs, the absorbed power both as the flux through the surface and as the losses in the layers
        @testset "Power balance, $sphere" for (sphere, sp) in (
            "lossless" => LayeredSphere(; radii=SVector(0.4, 1.0), filling=SVector(lossless, lossless)),
            "dielectric core" => LayeredSphere(; radii=SVector(0.3, 0.55, 0.8, 1.0), filling=SVector(dense, active, lossless, lossy)),
            "PEC core" => LayeredSpherePEC(; radii=SVector(0.3, 0.6, 1.0), filling=SVector(lossy, dense)),
        )
            Pext = extinguished(sp, ex)
            ΔPrad = radiatedChange(sp, ex)
            Pflux = absorbedFlux(sp, ex)
            scale = abs(Pext) + abs(ΔPrad)

            @test abs(Pext - ΔPrad - Pflux) < 1e-5 * scale
            if sphere == "lossless"
                @test abs(Pflux) < 1e-5 * scale
            else
                @test abs(Pflux - absorbedVolume(sp, ex)) < 1e-5 * scale
            end
        end

        @testset "Locations are not modified" begin
            sp = LayeredSphere(; radii=SVector(0.5, 1.0), filling=SVector(dense, lossy))
            points = [vec(points_cartNF_inside); vec(points_cartNF)]
            original = copy(points)

            for Q in (ElectricField, MagneticField, FarField)
                field(ex, Q(points))
                scatteredfield(sp, ex, Q(points))
                Q == FarField || field(sp, ex, Q(points))
            end
            @test points == original
        end
    end

    @testset "Truncation" begin
        sp = LayeredSphere(; radii=SVector(0.5, 1.0), filling=SVector(dense, lossy))
        spPEC = LayeredSpherePEC(; radii=SVector(0.5, 1.0), filling=SVector(active))

        # a ring close to the sphere: a_L/r′ = 0.95, the terms decrease slowly
        geometry = (; center=SVector(0.0, 0.0, sqrt((1 / 0.95)^2 - 0.25)), orientation=SVector(0.0, 0.0, 1.0), radius=0.5)
        points = [SVector(0.0, 0.0, 1.0001), SVector(0.3, 0.0, 0.96), SVector(0.2, 0.1, 0.6), SVector(1.5, 0.0, 0.0)]

        @testset "$name" for (name, ring) in (("Electric ring", electricRingCurrent), ("Magnetic ring", magneticRingCurrent))
            ex = ring(; frequency=f, embedding=embedding, geometry...)

            for s in (sp, spPEC)
                nmax = SphericalScattering.ringTruncation(s, ex, 1e-12)
                for Q in (ElectricField, MagneticField)
                    F = scatteredfield(s, ex, Q(points))
                    @test all(p -> all(isfinite, p), F)
                    @test relativeDifference(F, scatteredfield(s, ex, Q(points); parameter=Parameter(2 * nmax, 1e-12))) < 1e-10

                    # a given number of orders is used as it is
                    @test relativeDifference(scatteredfield(s, ex, Q(points); parameter=Parameter(5, 1e-12)), F) > 1e-6
                end
            end

            @test_throws ErrorException scatteredfield(sp, ex, ElectricField(points); parameter=Parameter(0, 1e-12))
        end
    end
end


@testitem "Ring currents: layered sphere against BEAST" setup = [Setup, BEASTSetup, RingIntegral] begin

    f = 3e7
    ω = 2π * f

    # background, shell and core differ in ε and in μ, so that exchanging them matters
    embedding = Medium(1.5 * 𝜀, 1.2 * 𝜇)
    shell = Medium((3.0 - 0.5im) * 𝜀, (2.0 - 0.3im) * 𝜇)
    core = Medium((12.0 - 6.0im) * 𝜀, (1.0 + 0.0im) * 𝜇)

    coreRadius = 0.5

    wavenumber(m) = ω * sqrt(m.ε * m.μ)
    impedance(m) = sqrt(m.μ / m.ε)

    k0, k1, k2 = wavenumber(embedding), wavenumber(shell), wavenumber(core)
    η0, η1, η2 = impedance(embedding), impedance(shell), impedance(core)

    # ----- the incident fields for BEAST: not taken from this package, so that a wrong sign is not cancelled
    struct RingField{E}
        ex::E
        component::Int # 1: electric field, 2: magnetic field
    end

    (F::RingField)(p) = ringIntegral(F.ex, p)[F.component]

    BEAST.cross(::BEAST.NormalVector, F::RingField) = CrossTraceMW(F)
    BEAST.scalartype(::RingField) = ComplexF64

    # ----- the outer surface (RT of the setup) and the interface to the core (RTc)
    Γc = meshsphere(coreRadius, 0.25)
    RTc = raviartthomas(Γc)

    No = numfunctions(RT)
    Nc = numfunctions(RTc)

    𝓣(m) = Maxwell3D.singlelayer(; wavenumber=wavenumber(m), alpha=(-im * m.μ * ω), beta=1 / (-im * m.ε * ω))
    𝓚(m) = Maxwell3D.doublelayer(; wavenumber=wavenumber(m))

    𝓣0, 𝓣1, 𝓣2 = 𝓣(embedding), 𝓣(shell), 𝓣(core)
    𝓚0, 𝓚1, 𝓚2 = 𝓚(embedding), 𝓚(shell), 𝓚(core)

    # T_xy: tested on surface x, expanded on surface y (o: outer surface, c: core)
    T0oo, T1oo = Matrix(assemble(𝓣0, RT, RT)), Matrix(assemble(𝓣1, RT, RT))
    K0oo, K1oo = Matrix(assemble(𝓚0, RT, RT)), Matrix(assemble(𝓚1, RT, RT))
    T1oc, K1oc = Matrix(assemble(𝓣1, RT, RTc)), Matrix(assemble(𝓚1, RT, RTc))
    T1co, K1co = Matrix(assemble(𝓣1, RTc, RT)), Matrix(assemble(𝓚1, RTc, RT))
    T1cc, K1cc = Matrix(assemble(𝓣1, RTc, RTc)), Matrix(assemble(𝓚1, RTc, RTc))
    T2cc, K2cc = Matrix(assemble(𝓣2, RTc, RTc)), Matrix(assemble(𝓚2, RTc, RTc))

    # ----- PMCHWT on both surfaces: tangential E and H continuous
    # the currents j = n × H, m = E × n radiate E = T j - K m, H = T m/η² + K j into the exterior of their surface, and the
    # negative into its interior; unknowns [m_o; j_o; m_c; j_c]
    Zdielectric = lu(
        [
            -(K0oo + K1oo) (T0oo + T1oo) K1oc -T1oc
            (T0oo / η0^2 + T1oo / η1^2) (K0oo + K1oo) -T1oc / η1^2 -K1oc
            K1co -T1co -(K1cc + K2cc) (T1cc + T2cc)
            -T1co / η1^2 -K1co (T1cc / η1^2 + T2cc / η2^2) (K1cc + K2cc)
        ],
    )

    # PEC core: m_c = 0 and the tangential E vanishes on the core; unknowns [m_o; j_o; j_c]
    Zpec = lu([
        -(K0oo + K1oo) (T0oo + T1oo) -T1oc
        (T0oo / η0^2 + T1oo / η1^2) (K0oo + K1oo) -K1oc
        K1co -T1co T1cc
    ])

    # fields of the surface currents
    radiated(𝓣, j, 𝓚, m, points, X) =
        potential(MWSingleLayerField3D(𝓣), points, j, X) .+ potential(BEAST.MWDoubleLayerField3D(𝓚), points, m, X)

    farfield(jo, mo) =
        -im * k0 / (4π) *
        (potential(MWFarField3D(𝓣0), points_cartFF, jo, RT) .+ potential(BEAST.MWDoubleLayerFarField3D(𝓚0), points_cartFF, -mo, RT))

    worstCase(F, F_MoM) = maximum(20 * log10.(norm.(F - F_MoM) ./ maximum(norm.(F)))) # dB

    pointsShell = getDefaultPoints(0.75)[1]
    pointsCore = getDefaultPoints(0.25)[1]

    layered = LayeredSphere(; radii=SVector(coreRadius, spRadius), filling=SVector(core, shell))
    layeredPEC = LayeredSpherePEC(; radii=SVector(coreRadius, spRadius), filling=SVector(shell))

    @testset "$name, $position" for (name, ring) in (("Electric ring", electricRingCurrent), ("Magnetic ring", magneticRingCurrent)),
        (position, geometry) in ringPositions

        ex = ring(; frequency=f, embedding=embedding, amplitude=2.0, geometry...)

        e = Vector(assemble((n × RingField(ex, 1)) × n, RT))
        h = Vector(assemble((n × RingField(ex, 2)) × n, RT))

        @testset "Dielectric core" begin
            x = Zdielectric \ [-e; -h; zeros(ComplexF64, 2 * Nc)]
            mo, jo = x[1:No], x[(No + 1):(2 * No)]
            mc, jc = x[(2 * No + 1):(2 * No + Nc)], x[(2 * No + Nc + 1):end]

            E0_MoM = radiated(𝓣0, jo, 𝓚0, -mo, points_cartNF, RT)
            H0_MoM = radiated(𝓣0, mo / η0^2, 𝓚0, jo, points_cartNF, RT)
            E1_MoM = radiated(𝓣1, -jo, 𝓚1, mo, pointsShell, RT) .+ radiated(𝓣1, jc, 𝓚1, -mc, pointsShell, RTc)
            H1_MoM = radiated(𝓣1, -mo / η1^2, 𝓚1, -jo, pointsShell, RT) .+ radiated(𝓣1, mc / η1^2, 𝓚1, jc, pointsShell, RTc)
            E2_MoM = radiated(𝓣2, -jc, 𝓚2, mc, pointsCore, RTc)
            H2_MoM = radiated(𝓣2, -mc / η2^2, 𝓚2, -jc, pointsCore, RTc)

            # this package: scattered fields outside, total fields inside
            @test worstCase(scatteredfield(layered, ex, ElectricField(points_cartNF)), E0_MoM) < -23 # dB
            @test worstCase(scatteredfield(layered, ex, MagneticField(points_cartNF)), H0_MoM) < -23 # dB
            @test worstCase(field(layered, ex, ElectricField(pointsShell)), E1_MoM) < -25 # dB
            @test worstCase(field(layered, ex, MagneticField(pointsShell)), H1_MoM) < -25 # dB
            @test worstCase(field(layered, ex, ElectricField(pointsCore)), E2_MoM) < -30 # dB
            @test worstCase(field(layered, ex, MagneticField(pointsCore)), H2_MoM) < -30 # dB
            @test worstCase(scatteredfield(layered, ex, FarField(points_cartFF)), farfield(jo, mo)) < -23 # dB
        end

        @testset "PEC core" begin
            x = Zpec \ [-e; -h; zeros(ComplexF64, Nc)]
            mo, jo, jc = x[1:No], x[(No + 1):(2 * No)], x[(2 * No + 1):end]

            E0_MoM = radiated(𝓣0, jo, 𝓚0, -mo, points_cartNF, RT)
            H0_MoM = radiated(𝓣0, mo / η0^2, 𝓚0, jo, points_cartNF, RT)
            E1_MoM = radiated(𝓣1, -jo, 𝓚1, mo, pointsShell, RT) .+ radiated(𝓣1, jc, 𝓚1, zeros(ComplexF64, Nc), pointsShell, RTc)
            H1_MoM =
                radiated(𝓣1, -mo / η1^2, 𝓚1, -jo, pointsShell, RT) .+ radiated(𝓣1, zeros(ComplexF64, Nc), 𝓚1, jc, pointsShell, RTc)

            @test worstCase(scatteredfield(layeredPEC, ex, ElectricField(points_cartNF)), E0_MoM) < -23 # dB
            @test worstCase(scatteredfield(layeredPEC, ex, MagneticField(points_cartNF)), H0_MoM) < -23 # dB
            @test worstCase(field(layeredPEC, ex, ElectricField(pointsShell)), E1_MoM) < -25 # dB
            @test worstCase(field(layeredPEC, ex, MagneticField(pointsShell)), H1_MoM) < -25 # dB
            @test worstCase(scatteredfield(layeredPEC, ex, FarField(points_cartFF)), farfield(jo, mo)) < -23 # dB
        end
    end
end
