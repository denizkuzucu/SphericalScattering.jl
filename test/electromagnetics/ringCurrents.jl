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
