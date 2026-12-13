
"""
    field(excitation::ElectricRingCurrent, quantity::Field; parameter::Parameter=Parameter())

Compute the field scattered by a PEC, dielectric, or layered sphere (dielectric or PEC core), for a ring current.

Coefficients which do not depend on the point are computed once by [`seriesCoefficients`](@ref) (`nothing` for the PEC
and the dielectric sphere, whose series are summed adaptively at each point).
"""
function scatteredfield(sphere::Sphere, excitation::RingCurrent, quantity::Field; parameter::Parameter=Parameter())

    T = typeof(excitation.frequency)

    excitation.orientation × excitation.center == SVector{3,T}(0, 0, 0) ||
        error("The ring current is not perpendicular to the sphere.")

    sqrt(norm(excitation.center)^2 + excitation.radius^2) > sphere.radius || error("The ring current has to be outside of the sphere.")

    F = zeros(SVector{3,Complex{T}}, size(quantity.locations))

    # --- distinguish electric/magnetic current
    fieldType, exc = getFieldType(excitation, quantity)
    sp = getSphere(sphere, excitation)

    # --- coefficients which do not depend on the point (`nothing` if computed at each point)
    coeffs = seriesCoefficients(sp, exc; parameter=parameter)

    # --- translate/rotate coordinates
    points = rotate(excitation, quantity.locations; inverse=true)

    p = progress(length(points))

    # --- compute field in Cartesian representation
    @tasks for ind in eachindex(points)
        F[ind] = scatteredfield(sp, exc, coeffs, points[ind], fieldType; parameter=parameter)
        next!(p)
    end

    finish!(p)

    # --- rotate resulting field
    rotate!(excitation, F; inverse=false)

    return F
end


"""
    seriesCoefficients(sphere::Sphere, excitation::RingCurrent; parameter::Parameter=Parameter())

Coefficients computed once for all points. For the PEC and the dielectric sphere there are none (`nothing`): the
coefficients are then computed order by order at each point, until the series has converged.
"""
function seriesCoefficients(sphere::Sphere, excitation::RingCurrent; parameter::Parameter=Parameter())
    return nothing
end

"""
    scatteredfield(sphere::Sphere, excitation::RingCurrent, ::Nothing, point, quantity::Field; parameter::Parameter=Parameter())

Without precomputed coefficients, the series is summed adaptively at `point`.
"""
function scatteredfield(sphere::Sphere, excitation::RingCurrent, ::Nothing, point, quantity::Field; parameter::Parameter=Parameter())
    return scatteredfield(sphere, excitation, point, quantity; parameter=parameter)
end

"""
    getSphere(sphere::Sphere, excitation::RingCurrent)

Do nothing.
"""
function getSphere(sphere::Sphere, excitation::RingCurrent)
    return sphere
end


"""
    getSphere(sphere::Sphere{<:Dielectric}, excitation::MagneticRingCurrent)

Exchange μ and ε of the filling for a magnetic current (duality relations), as `getFieldType` does for the embedding.
"""
function getSphere(sphere::Sphere{<:Dielectric}, excitation::MagneticRingCurrent)

    filling = sphere.boundary.filling

    return DielectricSphere(; radius=sphere.radius, filling=Medium(filling.μ, filling.ε))
end




"""
    getSphere(sphere::Sphere{<:Layered{<:Dielectric}}, excitation::MagneticRingCurrent)

Exchange μ and ε of the core and of all shells for a magnetic current (duality relations), as `getFieldType` does for
the embedding.
"""
function getSphere(sphere::Sphere{<:Layered{<:Dielectric}}, excitation::MagneticRingCurrent)

    layers = sphere.boundary
    core   = layers.core.filling

    shells = map(m -> Medium(m.μ, m.ε), layers.filling)

    return Sphere(sphere.radius, Layered(layers.radii, shells, Dielectric(Medium(core.μ, core.ε))))
end



"""
    getSphere(sphere::Sphere{<:Layered{PEC}}, excitation::MagneticRingCurrent)

Exchange μ and ε of all shells for a magnetic current (duality relations), as `getFieldType` does for the embedding.
The PEC core is kept: its condition for the magnetic current is imposed by [`ringCoreB`](@ref).
"""
function getSphere(sphere::Sphere{<:Layered{PEC}}, excitation::MagneticRingCurrent)

    layers = sphere.boundary

    shells = map(m -> Medium(m.μ, m.ε), layers.filling)

    return Sphere(sphere.radius, Layered(layers.radii, shells, PEC()))
end

"""
    scatteredfield(sphere::Union{Sphere{PEC},Sphere{<:Dielectric}}, excitation::RingCurrent, point, quantity::ElectricField; parameter::Parameter=Parameter())

Compute the electric field scattered by the PEC or dielectric sphere, where the ring current is placed along the z-axis.
Inside the dielectric sphere, the scattered field is the total field minus the incident one.

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Union{Sphere{PEC},Sphere{<:Dielectric}},
    excitation::RingCurrent,
    point,
    quantity::ElectricField;
    parameter::Parameter=Parameter(),
)

    point_sph = cart2sph(point) # [r ϑ φ]

    k  = wavenumber(excitation)
    I0 = excitation.amplitude
    R  = sqrt(norm(excitation.center)^2 + excitation.radius^2)    # distance loop-origin
    θ  = atan(excitation.radius, excitation.orientation ⋅ excitation.center)        # angle between z-axis and connection loop-origin

    T = typeof(k)

    ω = 2π * excitation.frequency
    μ = excitation.embedding.μ
    ε = excitation.embedding.ε

    eps = parameter.relativeAccuracy

    r = point_sph[1]

    r <= sphere.radius && sphere isa Sphere{PEC} && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # inside the PEC sphere the field is 0
    r == T(0.0) && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # in the center of the sphere the electric field is 0

    inside = r < sphere.radius
    kd = wavenumber(sphere, excitation, r) # wavenumber inside the sphere (only used if inside)
    εd = inside ? sphere.boundary.filling.ε : ε # permittivity inside the sphere (only used if inside)

    kr = k * r
    kR = k * R
    ka = k * sphere.radius
    kdr = kd * r

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    # first two values of the angular functions πₙ(x) = -dPₙ(x)/dx at cos ϑ and cos θ′: dPₙ(cos ϑ)/dϑ = sin ϑ πₙ(cos ϑ)
    πs  = [-one(T), -3 * cosϑ]
    πs′ = [-one(T), -3 * cosθ]

    Eϕ = Complex{T}(0.0) # initialize
    δE = T(Inf)
    n = 0

    try
        while δE > eps || n < 10
            n += 1                      # (for z0=0 the even expansion_coeff are 0)
            #expansion_coeff = (2 * n + 1) / 2 / n / (n + 1) * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, dₙ = scatterCoeff(sphere, excitation, n, ka)

            # amplitude of the incident field aₙ = j fₙ Ĥₙ(kr′), Jin (7.5.22) and (7.5.32)
            ĤkR = kR * sqrt(π / 2 / kR) * hankelh2(n + T(0.5), kR)              # Riccati-Hankel function
            fₙ  = im * ω * μ * ε / k * excitation.radius * I0 / R * (2 * n + 1) / (2 * n * (n + 1)) * sinθ * πs′[n]
            aₙ  = im * fₙ * ĤkR

            if inside # total field Jin (7.5.37) minus incident field
                Ĵkr = kr * sqrt(π / 2 / kr) * besselj(n + T(0.5), kr)  # Riccati-Bessel function
                Ĵkdr = kdr * sqrt(π / 2 / kdr) * besselj(n + T(0.5), kdr) # Riccati-Bessel function inside the sphere
                radial = aₙ * (dₙ * Ĵkdr / εd - Ĵkr / ε)
            else # scattered field: bₙ Ĥₙ(kr)/ε
                Ĥkr = kr * sqrt(π / 2 / kr) * hankelh2(n + T(0.5), kr)          # Riccati-Hankel function
                radial = cₙ * aₙ * Ĥkr / ε
            end

            ΔE = radial * sinϑ * πs[n]
            isodd(n) && (δE = abs(ΔE / Eϕ)) # relative change every second n (for z0=0 the even expansion_coeff are 0)

            Eϕ += ΔE

            # recurrence relationship for the next angular functions
            n > 1 && push!(πs, ((2 * n + 1) * cosϑ * πs[n] - (n + 1) * πs[n - 1]) / n)
            n > 1 && push!(πs′, ((2 * n + 1) * cosθ * πs′[n] - (n + 1) * πs′[n - 1]) / n)
        end
    catch
        # print("did not converge: n=$n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    Eϕ /= r

    return SVector{3,Complex{T}}(-Eϕ * sin(point_sph[3]), Eϕ * cos(point_sph[3]), 0.0) # convert to Cartesian representation
end



"""
    scatteredfield(sphere::Union{Sphere{PEC},Sphere{<:Dielectric}}, excitation::RingCurrent, point, quantity::MagneticField; parameter::Parameter=Parameter())

Compute the magnetic field scattered by the PEC or dielectric sphere, where the ring current is placed along the z-axis.
Inside the dielectric sphere, the scattered field is the total field minus the incident one.

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Union{Sphere{PEC},Sphere{<:Dielectric}},
    excitation::RingCurrent,
    point,
    quantity::MagneticField;
    parameter::Parameter=Parameter(),
)

    point_sph = cart2sph(point) # [r ϑ φ]

    k  = wavenumber(excitation)
    I0 = excitation.amplitude
    R  = sqrt(norm(excitation.center)^2 + excitation.radius^2)    # distance loop-origin
    θ  = atan(excitation.radius, excitation.orientation ⋅ excitation.center)        # angle between z-axis and connection loop-origin

    T = typeof(k)

    ω = 2π * excitation.frequency
    μ = excitation.embedding.μ
    ε = excitation.embedding.ε

    eps = parameter.relativeAccuracy

    r = point_sph[1]

    r <= sphere.radius && sphere isa Sphere{PEC} && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # inside the PEC sphere the field is 0

    inside = r < sphere.radius
    kd = wavenumber(sphere, excitation, r)              # wavenumber inside the sphere (only used if inside)
    εd = inside ? sphere.boundary.filling.ε : ε         # permittivity inside the sphere (only used if inside)
    μd = inside ? sphere.boundary.filling.μ : μ         # permeability inside the sphere (only used if inside)

    kr  = k * r
    kR  = k * R
    ka  = k * sphere.radius
    kdr = kd * r

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    if r == T(0.0) # in the center of the sphere only n = 1 contributes, Ĵ₁(x) → x²/3: H_z = j k/2 sin²θ′ I₀ Ĥ₁(kr′) (1 - d₁)
        _, d₁ = scatterCoeff(sphere, excitation, 1, ka)
        Ĥ₁kR = kR * sqrt(π / 2 / kR) * hankelh2(T(1.5), kR)
        Hz = im * k / 2 * sinθ^2 * I0 * Ĥ₁kR * (1 - d₁)
        return SVector{3,Complex{T}}(0.0, 0.0, Hz)
    end

    # first two values of the angular functions πₙ(x) = -dPₙ(x)/dx at cos ϑ and cos θ′ and of Pₙ(cos ϑ)
    πs  = [-one(T), -3 * cosϑ]
    πs′ = [-one(T), -3 * cosθ]
    Ps  = [cosϑ, (3 * cosϑ^2 - 1) / 2]

    Hr  = Complex{T}(0.0) # initialize
    Hϑ  = Complex{T}(0.0) # initialize
    δHr = T(Inf)
    n   = 0

    try
        while δHr > eps || n < 10
            n += 1                       # (for z0=0 the even expansion_coeff are 0)
            #expansion_coeff = (2 * n + 1) / 2 * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, dₙ = scatterCoeff(sphere, excitation, n, ka)

            # amplitude of the incident field aₙ = j fₙ Ĥₙ(kr′), Jin (7.5.22) and (7.5.32)
            ĤkR = kR * sqrt(π / 2 / kR) * hankelh2(n + T(0.5), kR)              # Riccati-Hankel function
            fₙ  = im * ω * μ * ε / k * excitation.radius * I0 / R * (2 * n + 1) / (2 * n * (n + 1)) * sinθ * πs′[n]
            aₙ  = im * fₙ * ĤkR

            if inside # total field minus incident field
                s       = sqrt(π / 2 / kr)
                sd      = sqrt(π / 2 / kdr)
                Ĵkr     = kr * s * besselj(n + T(0.5), kr)                         # Riccati-Bessel function
                dĴkr    = kr * s * besselj(n - T(0.5), kr) - n / kr * Ĵkr          # derivative Riccati-Bessel function
                Ĵkdr    = kdr * sd * besselj(n + T(0.5), kdr)                      # Riccati-Bessel function inside the sphere
                dĴkdr   = kdr * sd * besselj(n - T(0.5), kdr) - n / kdr * Ĵkdr     # derivative Riccati-Bessel function inside
                radial  = aₙ * (dₙ * Ĵkdr / (μd * εd) - Ĵkr / (μ * ε))
                dradial = aₙ * (kd * dₙ * dĴkdr / (μd * εd) - k * dĴkr / (μ * ε))
            else # scattered field
                s       = sqrt(π / 2 / kr)
                Ĥkr     = kr * s * hankelh2(n + T(0.5), kr)                        # Riccati-Hankel function
                dĤkr    = kr * s * hankelh2(n - T(0.5), kr) - n / kr * Ĥkr         # derivative Riccati-Hankel function
                radial  = cₙ * aₙ * Ĥkr / (μ * ε)
                dradial = k * cₙ * aₙ * dĤkr / (μ * ε)
            end

            ΔHr = n * (n + 1) * radial * Ps[n]
            ΔHϑ = dradial * sinϑ * πs[n]

            isodd(n) && (δHr = abs(ΔHr / Hr)) # relative change every second n (for z0=0 the even terms are 0)

            Hr += ΔHr
            Hϑ += ΔHϑ

            # recurrence relationships for the next angular functions
            n > 1 && push!(πs, ((2 * n + 1) * cosϑ * πs[n] - (n + 1) * πs[n - 1]) / n)
            n > 1 && push!(πs′, ((2 * n + 1) * cosθ * πs′[n] - (n + 1) * πs′[n - 1]) / n)
            n > 1 && push!(Ps, ((2 * n + 1) * cosϑ * Ps[n] - n * Ps[n - 1]) / (n + 1))

        end
    catch
        # print("did not converge: n=$n\n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    Hr /= im * ω * r^2
    Hϑ /= im * ω * r

    return convertSpherical2Cartesian(SVector{3,Complex{T}}(Hr, Hϑ, 0.0), point_sph)
end



"""
    scatteredfield(sphere::Union{Sphere{PEC},Sphere{<:Dielectric}}, excitation::ElectricRingCurrent, point, quantity::FarField; parameter::Parameter=Parameter())

Compute the electric far-field scattered by the PEC or dielectric sphere, where the ring current is placed along the z-axis.

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Union{Sphere{PEC},Sphere{<:Dielectric}},
    excitation::ElectricRingCurrent,
    point,
    quantity::FarField;
    parameter::Parameter=Parameter(),
)

    point_sph = cart2sph(point) # [r ϑ φ]

    k  = wavenumber(excitation)
    I0 = excitation.amplitude
    R  = sqrt(norm(excitation.center)^2 + excitation.radius^2)    # distance loop-origin
    θ  = atan(excitation.radius, excitation.orientation ⋅ excitation.center)        # angle between z-axis and connection loop-origin

    T = typeof(k)

    ω = 2π * excitation.frequency
    μ = excitation.embedding.μ
    ε = excitation.embedding.ε

    eps = parameter.relativeAccuracy

    kR = k * R
    ka = k * sphere.radius

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    # first two values of the angular functions πₙ(x) = -dPₙ(x)/dx at cos ϑ and cos θ′
    πs  = [-one(T), -3 * cosϑ]
    πs′ = [-one(T), -3 * cosθ]

    Eϕ = Complex{T}(0.0) # initialize
    δE = T(Inf)
    n  = 0

    try
        while δE > eps || n < 10
            n += 1                      # (for z0=0 the even expansion_coeff are 0)
            #expansion_coeff = (2 * n + 1) / 2 / n / (n + 1) * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, _ = scatterCoeff(sphere, excitation, n, ka)

            # amplitude of the incident field aₙ = j fₙ Ĥₙ(kr′), Jin (7.5.22) and (7.5.32)
            ĤkR = kR * sqrt(π / 2 / kR) * hankelh2(n + T(0.5), kR)              # Riccati-Hankel function
            fₙ  = im * ω * μ * ε / k * excitation.radius * I0 / R * (2 * n + 1) / (2 * n * (n + 1)) * sinθ * πs′[n]
            aₙ  = im * fₙ * ĤkR

            ΔE = cₙ * aₙ * im^(n + 1) / ε * sinϑ * πs[n]
            isodd(n) && (δE = abs(ΔE / Eϕ)) # relative change every second n (for z0=0 the even expansion_coeff are 0)

            Eϕ += ΔE

            # recurrence relationship for the next angular functions
            n > 1 && push!(πs, ((2 * n + 1) * cosϑ * πs[n] - (n + 1) * πs[n - 1]) / n)
            n > 1 && push!(πs′, ((2 * n + 1) * cosθ * πs′[n] - (n + 1) * πs′[n - 1]) / n)
        end
    catch
        # print("did not converge: n=$n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    return SVector{3,Complex{T}}(-Eϕ * sin(point_sph[3]), Eϕ * cos(point_sph[3]), 0.0) # convert to Cartesian representation
end



"""
    scatteredfield(sphere::Union{Sphere{PEC},Sphere{<:Dielectric}}, excitation::MagneticRingCurrent, point, quantity::FarField; parameter::Parameter=Parameter())

Compute the electric far-field scattered by the PEC or dielectric sphere, where the ring current is placed along the z-axis.

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Union{Sphere{PEC},Sphere{<:Dielectric}},
    excitation::MagneticRingCurrent,
    point,
    quantity::FarField;
    parameter::Parameter=Parameter(),
)

    point_sph = cart2sph(point) # [r ϑ φ]

    k  = wavenumber(excitation)
    I0 = excitation.amplitude
    R  = sqrt(norm(excitation.center)^2 + excitation.radius^2)    # distance loop-origin
    θ  = atan(excitation.radius, excitation.orientation ⋅ excitation.center)        # angle between z-axis and connection loop-origin

    T = typeof(k)

    ω = 2π * excitation.frequency
    μ = excitation.embedding.μ
    ε = excitation.embedding.ε

    eps = parameter.relativeAccuracy

    kR = k * R
    ka = k * sphere.radius

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    # first two values of the angular functions πₙ(x) = -dPₙ(x)/dx at cos ϑ and cos θ′
    πs  = [-one(T), -3 * cosϑ]
    πs′ = [-one(T), -3 * cosθ]

    Eϑ = Complex{T}(0.0) # initialize
    δE = T(Inf)
    n  = 0

    try
        while δE > eps || n < 10
            n += 1                      # (for z0=0 the even expansion_coeff are 0)
            #expansion_coeff = (2 * n + 1) / 2 / n / (n + 1) * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, _ = scatterCoeff(sphere, excitation, n, ka)

            # amplitude of the incident field aₙ = j fₙ Ĥₙ(kr′), Jin (7.5.22) and (7.5.32)
            ĤkR = kR * sqrt(π / 2 / kR) * hankelh2(n + T(0.5), kR)              # Riccati-Hankel function
            fₙ  = im * ω * μ * ε / k * excitation.radius * I0 / R * (2 * n + 1) / (2 * n * (n + 1)) * sinθ * πs′[n]
            aₙ  = im * fₙ * ĤkR

            ΔE = -cₙ * aₙ * im^(n + 1) / sqrt(ε * μ) * sinϑ * πs[n]
            isodd(n) && (δE = abs(ΔE / Eϑ)) # relative change every second n (for z0=0 the even terms are 0)

            Eϑ += ΔE

            # recurrence relationship for the next angular functions
            n > 1 && push!(πs, ((2 * n + 1) * cosϑ * πs[n] - (n + 1) * πs[n - 1]) / n)
            n > 1 && push!(πs′, ((2 * n + 1) * cosθ * πs′[n] - (n + 1) * πs′[n - 1]) / n)
        end
    catch
        # print("did not converge: n=$n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    return SVector{3,Complex{T}}(
        Eϑ * cos(point_sph[2]) * cos(point_sph[3]), Eϑ * cos(point_sph[2]) * sin(point_sph[3]), -Eϑ * sin(point_sph[2])
    ) # convert to Cartesian representation
end



"""
    scatterCoeff(sphere::Sphere{PEC}, excitation::ElectricRingCurrent, n::Int, ka)

Scattering coefficients for an electric ring current and a PEC sphere, Jin (7.5.35):
``cₙ = bₙ/aₙ = -Ĵₙ(ka)/Ĥₙ(ka)`` (``E_φ = 0`` on the sphere) and ``dₙ = 0`` (no field inside).
"""
function scatterCoeff(sphere::Sphere{PEC}, excitation::ElectricRingCurrent, n::Int, ka)

    T = typeof(excitation.frequency)

    s = sqrt(π / 2 / ka)
    Ĵ = ka * s * besselj(n + T(0.5), ka)  # Riccati-Bessel function
    Ĥ = ka * s * hankelh2(n + T(0.5), ka) # Riccati-Hankel function

    return -Ĵ / Ĥ, zero(Ĵ) # cₙ and dₙ
end



"""
    scatterCoeff(sphere::Sphere{PEC}, excitation::MagneticRingCurrent, n::Int, ka)

Scattering coefficients for a magnetic ring current and a PEC sphere, the dual of Jin (7.5.35):
``cₙ = bₙ/aₙ = -Ĵₙ′(ka)/Ĥₙ′(ka)`` (``E_ϑ = 0`` on the sphere) and ``dₙ = 0`` (no field inside).
"""
function scatterCoeff(sphere::Sphere{PEC}, excitation::MagneticRingCurrent, n::Int, ka)

    T = typeof(excitation.frequency)

    s  = sqrt(π / 2 / ka)
    Ĵ  = ka * s * besselj(n + T(0.5), ka)                       # Riccati-Bessel function
    Ĥ  = ka * s * hankelh2(n + T(0.5), ka)                      # Riccati-Hankel function
    dĴ = ka * s * besselj(n - T(0.5), ka) - n / ka * Ĵ          # derivative Riccati-Bessel function
    dĤ = ka * s * hankelh2(n - T(0.5), ka) - n / ka * Ĥ         # derivative Riccati-Hankel function

    return -dĴ / dĤ, zero(dĴ) # cₙ and dₙ
end



"""
    scatterCoeff(sphere::Sphere{<:Dielectric}, excitation::RingCurrent, n::Int, ka)

Scattering coefficients for a ring current and a dielectric sphere, Jin (7.5.41)-(7.5.42): with ``E_φ`` and ``H_ϑ``
continuous at ``r = a``, i.e. ``(Ĵₙ(ka) + cₙ Ĥₙ(ka))/ε = dₙ Ĵₙ(k_d a)/ε_d`` and
``(Ĵₙ′(ka) + cₙ Ĥₙ′(ka))/k = dₙ Ĵₙ′(k_d a)/k_d``,

``cₙ = bₙ/aₙ = (√μᵣ Ĵₙ′ Ĵₙ(k_d a) - √εᵣ Ĵₙ Ĵₙ′(k_d a)) / D``,   ``dₙ = j εᵣ √μᵣ / D``,
``D = √εᵣ Ĥₙ Ĵₙ′(k_d a) - √μᵣ Ĥₙ′ Ĵₙ(k_d a)``.
For a magnetic ring current the filling and the embedding are exchanged (duality) before.
"""
function scatterCoeff(sphere::Sphere{<:Dielectric}, excitation::RingCurrent, n::Int, ka)

    T = typeof(excitation.frequency)

    εᵣ = sphere.boundary.filling.ε / excitation.embedding.ε
    μᵣ = sphere.boundary.filling.μ / excitation.embedding.μ

    kda = wavenumber(sphere, excitation, zero(T)) * sphere.radius # k_d a

    s = sqrt(π / 2 / ka)
    Ĵ = ka * s * besselj(n + T(0.5), ka) # Riccati-Bessel function
    Ĥ = ka * s * hankelh2(n + T(0.5), ka) # Riccati-Hankel function
    dĴ = ka * s * besselj(n - T(0.5), ka) - n / ka * Ĵ # derivative Riccati-Bessel function
    dĤ = ka * s * hankelh2(n - T(0.5), ka) - n / ka * Ĥ # derivative Riccati-Hankel function

    sd = sqrt(π / 2 / kda)
    Ĵd = kda * sd * besselj(n + T(0.5), kda)                 # Riccati-Bessel function inside the sphere
    dĴd = kda * sd * besselj(n - T(0.5), kda) - n / kda * Ĵd # derivative Riccati-Bessel function inside the sphere

    D = √εᵣ * Ĥ * dĴd - √μᵣ * dĤ * Ĵd # denominator of Jin (7.5.41)-(7.5.42)

    cₙ = (√μᵣ * dĴ * Ĵd - √εᵣ * Ĵ * dĴd) / D # Jin (7.5.41)
    dₙ = im * εᵣ * √μᵣ / D                   # Jin (7.5.42)

    return cₙ, dₙ
end


"""
    ringRiccatiD1(z, nmax::Int)

Logarithmic derivatives ``D⁽¹⁾ₙ(z) = Ĵₙ′(z)/Ĵₙ(z)`` for `n = 0 … nmax` (stored at the index `n + 1`), by the
downward recurrence ``D⁽¹⁾ₙ₋₁(z) = n/z - 1/(D⁽¹⁾ₙ(z) + n/z)``, started with zero at an order
well above `nmax` and `|z|`.
"""
function ringRiccatiD1(z::Complex{T}, nmax::Int) where {T}

    nstart = max(nmax, ceil(Int, abs(z)))
    nstart += ceil(Int, 8 * cbrt(nstart)) + 15

    D1 = Vector{Complex{T}}(undef, nmax + 1)
    D  = zero(z)

    for n in nstart:-1:1
        D = n / z - 1 / (D + n / z)     # D⁽¹⁾ₙ₋₁ from D⁽¹⁾ₙ
        n <= nmax + 1 && (D1[n] = D)     # D⁽¹⁾ₙ₋₁ is stored at the index n
    end

    return D1
end

"""
    ringRiccatiJ1Scaled(z, D1₁)

``e^{-jσz} Ĵ₁(z)`` with σ = 1 for Im z ≤ 0 and σ = -1 otherwise returns σ and the scaled value.
``Ĵ₁ = Ĵ₀/(D⁽¹⁾₁ + 1/z)``, ``Ĵ₀ = sin z``, or, if ``|D⁽¹⁾₁ + 1/z| < 1``, ``Ĵ₁ = sin z/z - cos z``.
"""
function ringRiccatiJ1Scaled(z, D1₁)
    σ = imag(z) <= 0 ? 1 : -1
    e = expm1(-2im * σ * z)          # e^{-2jσz} - 1
    s = σ * im * e / 2               # e^{-jσz} sin z
    d = D1₁ + 1 / z                  # Ĵ₀/Ĵ₁
    abs(d) >= 1 && return σ, s / d
    return σ, s / z - (1 + e / 2)    # e^{-jσz} (sin z/z - cos z)
end

"""
    ringRiccatiD3(z, D1, nmax::Int)

Logarithmic derivatives ``D⁽³⁾ₙ(z) = Ĥₙ′(z)/Ĥₙ(z)`` and products ``Pₙ(z) = Ĵₙ(z) Ĥₙ(z)`` for `n = 0 … nmax`
(index `n + 1`), by the upward recurrences:
``Pₙ = Pₙ₋₁ (n/z - D⁽³⁾ₙ₋₁)/(D⁽¹⁾ₙ + n/z)``, ``P₀ = j sin z e^{-jz}``,
``D⁽³⁾ₙ = -n/z + 1/(n/z - D⁽³⁾ₙ₋₁)``, ``D⁽³⁾₀ = -j``,
or, for Im z > 0, the Wronskian ``Ĵₙ Ĥₙ′ - Ĵₙ′ Ĥₙ = -j``: ``D⁽³⁾ₙ = D⁽¹⁾ₙ - j/Pₙ``.
"""
function ringRiccatiD3(z::Complex{T}, D1::Vector{Complex{T}}, nmax::Int) where {T}

    D3 = Vector{Complex{T}}(undef, nmax + 1)
    P  = Vector{Complex{T}}(undef, nmax + 1)

    D3[1] = -im
    σ, Ĵ₁ˢ = ringRiccatiJ1Scaled(z, D1[2])

    if imag(z) <= 0
        P[1] = -expm1(-2im * z) / 2 
        P[2] = exp(im * (σ - 1) * z) * Ĵ₁ˢ * (im / z - 1)

        for n in 1:nmax
            n >= 2 && (P[n + 1] = P[n] * (n / z - D3[n]) / (D1[n + 1] + n / z))
            D3[n + 1] = -n / z + 1 / (n / z - D3[n])
        end
    
    else
        R = -2 / expm1(-2im * z)  # 1/(Ĵ₀Ĥ₀)
        P[1] = inv(R)   

        for n in 1:nmax
            R = n == 1 ? exp(-im * (σ - 1) * z) / (Ĵ₁ˢ * (im / z - 1)) : R * (D1[n + 1] + n / z) / (n / z - D3[n])
            P[n + 1] = inv(R)                               # only used in the background, where Im z = 0
            D3[n + 1] = D1[n + 1] - im * R
        end
    end

    return D3, P
end

"""
    ringRiccatiLogDerivatives(z, nmax::Int)

``D⁽¹⁾ₙ(z)``, ``D⁽³⁾ₙ(z)`` and ``Ĵₙ(z)Ĥₙ(z)`` for `n = 0 … nmax` (index `n + 1`).
"""
function ringRiccatiLogDerivatives(z::Complex, nmax::Int)
    D1    = ringRiccatiD1(z, nmax)
    D3, P = ringRiccatiD3(z, D1, nmax)
    return D1, D3, P
end

"""
    ringSineRatio(z₁, z₂)

``sin z₁/sin z₂ = Ĵ₀(z₁)/Ĵ₀(z₂)``, without overflow for a large imaginary part.
"""
function ringSineRatio(z₁, z₂)
    if imag(z₂) <= 0
        return exp(im * (z₁ - z₂)) * expm1(-2im * z₁) / expm1(-2im * z₂)
    else
        return exp(-im * (z₁ - z₂)) * expm1(2im * z₁) / expm1(2im * z₂)
    end
end

"""
    ringRiccatiQ1(z₁, D1z₁, z₂, D1z₂, nmax::Int)

``Q⁽¹⁾ₙ(z₁, z₂) = Ĵₙ(z₁)/Ĵₙ(z₂)`` for `n = 0 … nmax` (index `n + 1`):
``Q⁽¹⁾ₙ = Q⁽¹⁾ₙ₋₁ (D⁽¹⁾ₙ(z₂) + n/z₂)/(D⁽¹⁾ₙ(z₁) + n/z₁)``. Bounded for ``|z₁| ≤ |z₂|``.
"""
function ringRiccatiQ1(z₁, D1z₁, z₂, D1z₂, nmax::Int)

    Q = Vector{eltype(D1z₁)}(undef, nmax + 1)

    Q[1] = ringSineRatio(z₁, z₂)
    σ₁, Ĵ₁ˢz₁ = ringRiccatiJ1Scaled(z₁, D1z₁[2])
    σ₂, Ĵ₁ˢz₂ = ringRiccatiJ1Scaled(z₂, D1z₂[2])
    Q[2] = exp(im * (σ₁ * z₁ - σ₂ * z₂)) * Ĵ₁ˢz₁ / Ĵ₁ˢz₂      # Ĵ₁(z₁)/Ĵ₁(z₂)

    for n in 2:nmax
        Q[n + 1] = Q[n] * (D1z₂[n + 1] + n / z₂) / (D1z₁[n + 1] + n / z₁)
    end

    return Q
end

"""
    ringRiccatiQ3(z₁, D3z₁, z₂, D3z₂, nmax::Int)

``Q⁽³⁾ₙ(z₁, z₂) = Ĥₙ(z₁)/Ĥₙ(z₂)`` for `n = 0 … nmax` (index `n + 1`)
``Q⁽³⁾ₙ = Q⁽³⁾ₙ₋₁ (n/z₁ - D⁽³⁾ₙ₋₁(z₁))/(n/z₂ - D⁽³⁾ₙ₋₁(z₂))``, ``Q⁽³⁾₀ = e^{-j(z₁ - z₂)}``. Bounded for ``|z₁| ≥ |z₂|``.
"""
function ringRiccatiQ3(z₁, D3z₁, z₂, D3z₂, nmax::Int)

    Q = Vector{eltype(D3z₁)}(undef, nmax + 1)

    Q[1] = exp(-im * (z₁ - z₂))                               # Ĥ₀ = j e^{-jz}

    for n in 1:nmax
        Q[n + 1] = Q[n] * (n / z₁ - D3z₁[n]) / (n / z₂ - D3z₂[n])
    end

    return Q
end

"""
    ringRiccatiY(z₁, D1z₁, D3z₁, z₂, D1z₂, D3z₂, nmax::Int)

``Yₙ(z₁, z₂) = Q⁽¹⁾ₙ(z₁, z₂)/Q⁽³⁾ₙ(z₁, z₂)`` for `n = 0 … nmax` (index `n + 1`), by the product of the two recurrences. For ``|z₁| < |z₂|`` the quotient of separately computed ``Q⁽¹⁾ₙ`` and ``Q⁽³⁾ₙ`` overflows
"""
function ringRiccatiY(z₁, D1z₁, D3z₁, z₂, D1z₂, D3z₂, nmax::Int)

    Y = Vector{eltype(D1z₁)}(undef, nmax + 1)

    if imag(z₂) <= 0
        Y[1] = exp(2im * (z₁ - z₂)) * expm1(-2im * z₁) / expm1(-2im * z₂)  # sin z₁/sin z₂ ⋅ e^{j(z₁ - z₂)}
    else
        Y[1] = expm1(2im * z₁) / expm1(2im * z₂)
    end

    σ₁, Ĵ₁ˢz₁ = ringRiccatiJ1Scaled(z₁, D1z₁[2])
    σ₂, Ĵ₁ˢz₂ = ringRiccatiJ1Scaled(z₂, D1z₂[2])
    Y[2] = exp(im * (σ₁ * z₁ - σ₂ * z₂ + z₁ - z₂)) * Ĵ₁ˢz₁ / Ĵ₁ˢz₂ * (1 / z₂ - D3z₂[1]) / (1 / z₁ - D3z₁[1])

    for n in 2:nmax
        Y[n + 1] = Y[n] * (D1z₂[n + 1] + n / z₂) / (D1z₁[n + 1] + n / z₁) * (n / z₂ - D3z₂[n]) / (n / z₁ - D3z₁[n])
    end

    return Y
end

"""
    ringLegendre(cosϑ, sinϑ, nmax::Int)

``Pₙ(cos ϑ)`` and ``dPₙ(cos ϑ)/dϑ = sin ϑ πₙ(cos ϑ)`` for `n = 1 … nmax`, by the recurrences
``Pₙ₊₁ = ((2n + 1) cos ϑ Pₙ - n Pₙ₋₁)/(n + 1)``, ``P₀ = 1``, ``P₁ = cos ϑ``, and
``πₙ₊₁ = ((2n + 1) cos ϑ πₙ - (n + 1) πₙ₋₁)/n``, ``π₀ = 0``, ``π₁ = -1``, where ``πₙ(x) = -dPₙ(x)/dx``.
"""
function ringLegendre(cosϑ, sinϑ, nmax::Int)

    P  = zeros(typeof(cosϑ), nmax)
    dP = zeros(typeof(cosϑ), nmax)

    Pₙ₋₁, Pₙ = one(cosϑ), cosϑ
    πₙ₋₁, πₙ = zero(cosϑ), -one(cosϑ)

    for n in 1:nmax
        P[n]  = Pₙ
        dP[n] = sinϑ * πₙ

        Pₙ₋₁, Pₙ = Pₙ, ((2 * n + 1) * cosϑ * Pₙ - n * Pₙ₋₁) / (n + 1)
        πₙ₋₁, πₙ = πₙ, ((2 * n + 1) * cosϑ * πₙ - (n + 1) * πₙ₋₁) / n
    end

    return P, dP
end



"""
    LayeredRingCoefficients

Coefficients of a layered sphere excited by a ring current, for the orders `n = 1 … nmax` (column `n`).

Layer `l = 1 … L` fills ``a_{l-1} < r < a_l`` with `a[l]` = ``a_{l-1}`` and `a[l + 1]` = ``a_l``; ``a_L`` is the
radius of the sphere, ``a₀ = 0`` for a dielectric core and the radius of the core for a PEC core. `ε`, `μ`, `k` of the
layer `l` are stored at the index `l`, those of the background at `L + 1`.

With ``Aₙ = aₙ Ĵₙ(ka_L)``, ``aₙ = j fₙ Ĥₙ(kr′)`` the amplitude of the incident field, the radial functions are
- background, ``r > a_L``: ``Aₙ [Q⁽¹⁾ₙ(kr, ka_L) + B⁽ᴸ⁺¹⁾ₙ Q⁽³⁾ₙ(kr, ka_L)]`` (incident + scattered, for ``r < r′``),
- layer `l`: ``Aₙ [α̃⁽ˡ⁾ₙ Q⁽¹⁾ₙ(k_l r, k_l a_l) + β̃⁽ˡ⁾ₙ Q⁽³⁾ₙ(k_l r, k_l a_{l-1})]``,

where ``α̃⁽ˡ⁾ₙ = ᾱ⁽ˡ⁾ₙ/Aₙ`` and ``β̃⁽ˡ⁾ₙ = β̄⁽ˡ⁾ₙ/Aₙ`` 
`b[n]` is the scattering amplitude ``bₙ = Aₙ B⁽ᴸ⁺¹⁾ₙ/Ĥₙ(ka_L)``.

`D1in[l]`, `D3in[l]` are ``D⁽¹⁾``, ``D⁽³⁾`` at ``k_l a_{l-1}`` (empty if ``a_{l-1} = 0``), `D1out[l]` is ``D⁽¹⁾`` at
``k_l a_l``.
"""
struct LayeredRingCoefficients{T}
    nmax::Int
    L::Int
    a::Vector{T}
    ε::Vector{Complex{T}}
    μ::Vector{Complex{T}}
    k::Vector{Complex{T}}
    A::Vector{Complex{T}}
    B::Matrix{Complex{T}}
    α̃::Matrix{Complex{T}}
    β̃::Matrix{Complex{T}}
    b::Vector{Complex{T}}
    D1in::Vector{Vector{Complex{T}}}
    D3in::Vector{Vector{Complex{T}}}
    D1out::Vector{Vector{Complex{T}}}
end



"""
    ringLayers(sphere::Sphere{<:Layered{<:Dielectric}}, excitation::RingCurrent)

Interfaces ``a₀ … a_L`` (``a₀ = 0``) and ``ε``, ``μ``, ``k`` of the layers `1 … L` (the core and the shells) and of the
background (`L + 1`).
"""
function ringLayers(sphere::Sphere{<:Layered{<:Dielectric}}, excitation::RingCurrent)

    T = typeof(excitation.frequency)
    ω = 2π * excitation.frequency

    a = vcat(zero(T), collect(T, sphere.boundary.radii), T(sphere.radius))
    media = vcat([sphere.boundary.core.filling], collect(sphere.boundary.filling), [excitation.embedding])

    ε = Complex{T}[m.ε for m in media]
    μ = Complex{T}[m.μ for m in media]
    k = Complex{T}[ω * sqrt(ε[l] * μ[l]) for l in eachindex(media)]

    return a, ε, μ, k
end



"""
    ringLayers(sphere::Sphere{<:Layered{PEC}}, excitation::RingCurrent)

Interfaces ``a₀ … a_L`` (``a₀`` the radius of the PEC core) and ``ε``, ``μ``, ``k`` of the layers `1 … L` (the shells)
and of the background (`L + 1`).
"""
function ringLayers(sphere::Sphere{<:Layered{PEC}}, excitation::RingCurrent)

    T = typeof(excitation.frequency)
    ω = 2π * excitation.frequency

    a = vcat(collect(T, sphere.boundary.radii), T(sphere.radius))
    media = vcat(collect(sphere.boundary.filling), [excitation.embedding])

    ε = Complex{T}[m.ε for m in media]
    μ = Complex{T}[m.μ for m in media]
    k = Complex{T}[ω * sqrt(ε[l] * μ[l]) for l in eachindex(media)]

    return a, ε, μ, k
end



"""
    ringCoreB(core::Dielectric, excitation::RingCurrent, D1, D3, nmax::Int)

``B⁽¹⁾ₙ = 0``: in a dielectric core the radial function is regular at ``r = 0``, only ``Ĵₙ`` is present.
"""
function ringCoreB(core::Dielectric, excitation::RingCurrent, D1, D3, nmax::Int)
    return zeros(eltype(D1), nmax)
end

"""
    ringCoreB(core::PEC, excitation::ElectricRingCurrent, D1, D3, nmax::Int)

``B⁽¹⁾ₙ = -1`` at a PEC core for an electric ring current: ``E_φ(a₀) = 0``, i.e. ``α Ĵₙ(k₁a₀) + β Ĥₙ(k₁a₀) = 0``.
"""
function ringCoreB(core::PEC, excitation::ElectricRingCurrent, D1, D3, nmax::Int)
    return -ones(eltype(D1), nmax)
end

"""
    ringCoreB(core::PEC, excitation::MagneticRingCurrent, D1, D3, nmax::Int)

``B⁽¹⁾ₙ = -D⁽¹⁾ₙ(k₁a₀)/D⁽³⁾ₙ(k₁a₀)`` at a PEC core for a magnetic ring current (dual problem): ``E_ϑ(a₀) = 0``, i.e.
``α Ĵₙ′(k₁a₀) + β Ĥₙ′(k₁a₀) = 0``. `D1`, `D3` are given at ``k₁a₀``.
"""
function ringCoreB(core::PEC, excitation::MagneticRingCurrent, D1, D3, nmax::Int)
    return [-D1[n + 1] / D3[n + 1] for n in 1:nmax]
end



"""
    ringTruncation(sphere::Sphere{<:Layered}, excitation::RingCurrent, relativeAccuracy)

Number of orders for the layered sphere:
``⌈x + 11 x^{1/3} + 1⌉ + 15``, x the largest of ``|kr′|``, ``|k_l a_l|``, ``|k_l a_{l-1}|``, plus ``⌈ln(relativeAccuracy)/ln(a_L/r′)⌉`` for the source close to the
sphere.
"""
function ringTruncation(sphere::Sphere{<:Layered}, excitation::RingCurrent, relativeAccuracy)

    a, _, _, k = ringLayers(sphere, excitation)
    L = length(a) - 1

    r′ = sqrt(norm(excitation.center)^2 + excitation.radius^2)

    x = abs(k[L + 1] * r′)
    for l in 1:L
        x = max(x, abs(k[l] * a[l]), abs(k[l] * a[l + 1]))
    end

    nWave = ceil(Int, x + 11 * cbrt(x) + 1) + 15
    nSource = ceil(Int, log(relativeAccuracy) / log(a[L + 1] / r′))

    return nWave + nSource
end



"""
    seriesCoefficients(sphere::Sphere{<:Layered}, excitation::RingCurrent; parameter::Parameter=Parameter())

Coefficients of the layered sphere for all orders, computed once for all points, see [`ringLayeredCoefficients`](@ref).
The number of orders is `parameter.nmax` if it is non-negative, otherwise [`ringTruncation`](@ref).
"""
function seriesCoefficients(sphere::Sphere{<:Layered}, excitation::RingCurrent; parameter::Parameter=Parameter())

    parameter.nmax == 0 && error("The series of the ring current starts at n = 1: `nmax` has to be at least 1.")

    nmax = parameter.nmax > 0 ? parameter.nmax : ringTruncation(sphere, excitation, parameter.relativeAccuracy)

    return ringLayeredCoefficients(sphere, excitation, nmax)
end



"""
    ringLayeredCoefficients(sphere::Sphere{<:Layered}, excitation::RingCurrent, nmax::Int)

Coefficients of [`LayeredRingCoefficients`](@ref) by recursion for the electric ring current: at each
interface ``E_φ`` and ``H_ϑ`` are continuous.

A magnetic ring current is computed as the dual problem (ε ↔ μ, see [`getSphere`](@ref)); only its PEC core
differs, see [`ringCoreB`](@ref).
"""
function ringLayeredCoefficients(sphere::Sphere{<:Layered}, excitation::RingCurrent, nmax::Int)

    T = typeof(excitation.frequency)
    C = Complex{T}
    ω = 2π * excitation.frequency

    a, ε, μ, k = ringLayers(sphere, excitation)
    L = length(a) - 1

    # logarithmic derivatives at k_l a_{l-1} (l = 1 … L+1, if a_{l-1} > 0) and at k_l a_l (l = 1 … L)
    D1in  = [C[] for l in 1:(L + 1)]
    D3in  = [C[] for l in 1:(L + 1)]
    Pin   = [C[] for l in 1:(L + 1)]     # Ĵₙ Ĥₙ at k_l a_{l-1}
    D1out = [C[] for l in 1:L]
    D3out = [C[] for l in 1:L]

    for l in 1:(L + 1)
        a[l] > 0 && ((D1in[l], D3in[l], Pin[l]) = ringRiccatiLogDerivatives(k[l] * a[l], nmax))
    end
    for l in 1:L
        D1out[l], D3out[l], _ = ringRiccatiLogDerivatives(k[l] * a[l + 1], nmax)
    end

    B  = zeros(C, L + 1, nmax) # B⁽ˡ⁾ₙ
    Y  = zeros(C, L, nmax) # Yₙ(k_l a_{l-1}, k_l a_l)     (zero for a dielectric core, l = 1)
    Qᵢ = zeros(C, L, nmax) # Q⁽¹⁾ₙ(k_l a_{l-1}, k_l a_l)  (zero for a dielectric core, l = 1)

    # innermost B⁽¹⁾ₙ, given by the core
    B[1, :] = ringCoreB(sphere.boundary.core, excitation, D1in[1], D3in[1], nmax)

    # outward pass: B⁽ˡ⁺¹⁾ₙ from B⁽ˡ⁾ₙ at r = a_l
    for l in 1:L
        if a[l] > 0
            Q1 = ringRiccatiQ1(k[l] * a[l], D1in[l], k[l] * a[l + 1], D1out[l], nmax)
            Yl = ringRiccatiY(k[l] * a[l], D1in[l], D3in[l], k[l] * a[l + 1], D1out[l], D3out[l], nmax)
            for n in 1:nmax
                Qᵢ[l, n] = Q1[n + 1]
                Y[l, n]  = Yl[n + 1]
            end
        end

        X = ε[l] * k[l + 1] / (k[l] * ε[l + 1])

        for n in 1:nmax
            H = (D1out[l][n + 1] + Y[l, n] * B[l, n] * D3out[l][n + 1]) / (1 + Y[l, n] * B[l, n])  # H⁽ˡ⁾ₙ
            B[l + 1, n] = -(X * H - D1in[l + 1][n + 1]) / (X * H - D3in[l + 1][n + 1])
        end
    end

    # Aₙ = aₙ Ĵₙ(ka_L) = j fₙ Ĵₙ(ka_L) Ĥₙ(ka_L) Q⁽³⁾ₙ(kr′, ka_L), Jin (7.5.22) and (7.5.32)
    r′ = sqrt(norm(excitation.center)^2 + excitation.radius^2)                  # distance center-wire
    θ′ = atan(excitation.radius, excitation.orientation ⋅ excitation.center)    # polar angle of the wire

    _, dPθ′ = ringLegendre(cos(θ′), sin(θ′), nmax)

    zL = k[L + 1] * a[L + 1]             # k a_L
    zR = k[L + 1] * r′                   # k r′
    _, D3R, _ = ringRiccatiLogDerivatives(zR, nmax)
    Q3RL = ringRiccatiQ3(zR, D3R, zL, D3in[L + 1], nmax)  # Ĥₙ(kr′)/Ĥₙ(ka_L)

    A = zeros(C, nmax)
    b = zeros(C, nmax)

    invH = -im * exp(im * zL) # 1/Ĥ₀(ka_L)
    for n in 1:nmax
        invH /= n / zL - D3in[L + 1][n]  # 1/Ĥₙ = 1/(Ĥₙ₋₁ (n/z - D⁽³⁾ₙ₋₁))

        fₙ   = im * ω * μ[L + 1] * ε[L + 1] / k[L + 1] * excitation.radius * excitation.amplitude / r′ * (2 * n + 1) / (2 * n * (n + 1)) * dPθ′[n]
        A[n] = im * fₙ * Pin[L + 1][n + 1] * Q3RL[n + 1]
        b[n] = A[n] * B[L + 1, n] * invH  # Guo & Shen (18): bₙ Ĥₙ(ka_L) = B⁽ᴸ⁺¹⁾ₙ aₙ Ĵₙ(ka_L)
    end

    # inward pass, Guo & Shen (20), divided by Aₙ
    α̃ = zeros(C, L, nmax)
    β̃ = zeros(C, L, nmax)

    for n in 1:nmax
        L >= 1 && (α̃[L, n] = ε[L] / ε[L + 1] * (1 + B[L + 1, n]) / (1 + Y[L, n] * B[L, n]))
        for l in (L - 1):-1:1
            α̃[l, n] = ε[l] / ε[l + 1] * α̃[l + 1, n] * Qᵢ[l + 1, n] * (1 + B[l + 1, n]) / (1 + Y[l, n] * B[l, n])
        end
        for l in 1:L
            β̃[l, n] = Qᵢ[l, n] * B[l, n] * α̃[l, n]   # zero in a dielectric core
        end
    end

    return LayeredRingCoefficients{T}(nmax, L, a, ε, μ, k, A, B, α̃, β̃, b, D1in, D3in, D1out)
end



"""
    ringLayeredRadial(coeffs::LayeredRingCoefficients, r)

Radial functions of the orders `1 … nmax` at the radius `r` and the index `l` of its layer (`L + 1`: background):
`U`, `dU` of the field in the layer and their derivatives with respect to ``k_l r``, and `Uᵢ`, `dUᵢ` of the incident
field (zero in the background, where only the scattered field is expanded):

background: ``U = Aₙ B⁽ᴸ⁺¹⁾ₙ Q⁽³⁾ₙ(kr, ka_L)``, ``dU = U D⁽³⁾ₙ(kr)``

layer `l`: ``U = Aₙ [α̃⁽ˡ⁾ₙ Q⁽¹⁾ₙ(k_l r, k_l a_l) + β̃⁽ˡ⁾ₙ Q⁽³⁾ₙ(k_l r, k_l a_{l-1})]``,
  ``dU = Aₙ [α̃⁽ˡ⁾ₙ Q⁽¹⁾ₙ(k_l r, k_l a_l) D⁽¹⁾ₙ(k_l r) + β̃⁽ˡ⁾ₙ Q⁽³⁾ₙ(k_l r, k_l a_{l-1}) D⁽³⁾ₙ(k_l r)]``,
  ``Uᵢ = Aₙ Q⁽¹⁾ₙ(kr, ka_L)``, ``dUᵢ = Uᵢ D⁽¹⁾ₙ(kr)``.
"""
function ringLayeredRadial(coeffs::LayeredRingCoefficients{T}, r) where {T}

    a, k, L, nmax = coeffs.a, coeffs.k, coeffs.L, coeffs.nmax

    l = something(findfirst(i -> r < a[i + 1], 1:L), L + 1)

    U   = zeros(Complex{T}, nmax)
    dU  = zeros(Complex{T}, nmax)
    Uᵢ  = zeros(Complex{T}, nmax)
    dUᵢ = zeros(Complex{T}, nmax)

    z = k[l] * r
    D1z, D3z, _ = ringRiccatiLogDerivatives(z, nmax)

    if l == L + 1 # background: scattered field
        Q3 = ringRiccatiQ3(z, D3z, k[l] * a[l], coeffs.D3in[l], nmax)
        for n in 1:nmax
            U[n]  = coeffs.A[n] * coeffs.B[l, n] * Q3[n + 1]
            dU[n] = U[n] * D3z[n + 1]
        end
        return l, U, dU, Uᵢ, dUᵢ
    end

    # layer l: total field
    Q1 = ringRiccatiQ1(z, D1z, k[l] * a[l + 1], coeffs.D1out[l], nmax)
    for n in 1:nmax
        U[n]  = coeffs.A[n] * coeffs.α̃[l, n] * Q1[n + 1]
        dU[n] = U[n] * D1z[n + 1]
    end
    if a[l] > 0 # outgoing part (not in a dielectric core)
        Q3 = ringRiccatiQ3(z, D3z, k[l] * a[l], coeffs.D3in[l], nmax)
        for n in 1:nmax
            β     = coeffs.A[n] * coeffs.β̃[l, n] * Q3[n + 1]
            U[n]  += β
            dU[n] += β * D3z[n + 1]
        end
    end

    # incident field, expanded in the background medium
    zᵢ = k[L + 1] * r
    D1zᵢ, _, _ = ringRiccatiLogDerivatives(zᵢ, nmax)
    Q1ᵢ = ringRiccatiQ1(zᵢ, D1zᵢ, k[L + 1] * a[L + 1], coeffs.D1in[L + 1], nmax)
    for n in 1:nmax
        Uᵢ[n]  = coeffs.A[n] * Q1ᵢ[n + 1]
        dUᵢ[n] = Uᵢ[n] * D1zᵢ[n + 1]
    end

    return l, U, dU, Uᵢ, dUᵢ
end



"""
    scatteredfield(sphere::Sphere{<:Layered}, excitation::RingCurrent, coeffs::LayeredRingCoefficients, point, quantity::ElectricField; parameter::Parameter=Parameter())

Electric field scattered by the layered sphere at `point`, where the ring current is placed along the z-axis. Inside the
sphere the scattered field is the total field minus the incident one, Jin (7.1.27):
``E_φ = 1/r Σₙ [U/ε_l - Uᵢ/ε] dPₙ(cos ϑ)/dϑ``, see [`ringLayeredRadial`](@ref).

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Sphere{<:Layered},
    excitation::RingCurrent,
    coeffs::LayeredRingCoefficients{T},
    point,
    quantity::ElectricField;
    parameter::Parameter=Parameter(),
) where {T}

    point_sph = cart2sph(point) # [r ϑ φ]
    r = point_sph[1]

    r < coeffs.a[1] && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # inside the PEC core the field is 0 (a₀ = 0 for a dielectric core)
    r == T(0.0) && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # in the center of the sphere the electric field is 0

    _, dP = ringLegendre(cos(point_sph[2]), sin(point_sph[2]), coeffs.nmax)
    l, U, _, Uᵢ, _ = ringLayeredRadial(coeffs, r)

    εl = coeffs.ε[l]
    ε  = coeffs.ε[coeffs.L + 1]

    Eϕ = Complex{T}(0.0)
    for n in 1:(coeffs.nmax)
        Eϕ += (U[n] / εl - Uᵢ[n] / ε) * dP[n]
    end
    Eϕ /= r

    return SVector{3,Complex{T}}(-Eϕ * sin(point_sph[3]), Eϕ * cos(point_sph[3]), 0.0) # convert to Cartesian representation
end



"""
    scatteredfield(sphere::Sphere{<:Layered}, excitation::RingCurrent, coeffs::LayeredRingCoefficients, point, quantity::MagneticField; parameter::Parameter=Parameter())

Magnetic field scattered by the layered sphere at `point`, where the ring current is placed along the z-axis. Inside the
sphere the scattered field is the total field minus the incident one, Jin (7.1.28)-(7.1.29):
``H_r = 1/(jω r²) Σₙ n(n+1) [U/(μ_l ε_l) - Uᵢ/(με)] Pₙ(cos ϑ)``,
``H_ϑ = 1/(jω r) Σₙ [k_l dU/(μ_l ε_l) - k dUᵢ/(με)] dPₙ(cos ϑ)/dϑ``, see [`ringLayeredRadial`](@ref).

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Sphere{<:Layered},
    excitation::RingCurrent,
    coeffs::LayeredRingCoefficients{T},
    point,
    quantity::MagneticField;
    parameter::Parameter=Parameter(),
) where {T}

    point_sph = cart2sph(point) # [r ϑ φ]
    r = point_sph[1]

    ω = 2π * excitation.frequency
    L = coeffs.L
    ε = coeffs.ε[L + 1]
    μ = coeffs.μ[L + 1]
    k = coeffs.k[L + 1]

    r < coeffs.a[1] && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # inside the PEC core the field is 0 (a₀ = 0 for a dielectric core)

    if r == T(0.0) # center of the dielectric core: only n = 1, Ĵ₁(x) → x²/3: H_z = 2ω A₁/(3j) [α̃⁽¹⁾₁/Ĵ₁(k₁a₁) - 1/Ĵ₁(ka_L)]
        Ĵ₁(z) = z * sqrt(π / 2 / z) * besselj(T(1.5), z)
        Hz = 2 * ω * coeffs.A[1] / (3 * im) * (coeffs.α̃[1, 1] / Ĵ₁(coeffs.k[1] * coeffs.a[2]) - 1 / Ĵ₁(k * coeffs.a[L + 1]))
        return SVector{3,Complex{T}}(0.0, 0.0, Hz)
    end

    P, dP = ringLegendre(cos(point_sph[2]), sin(point_sph[2]), coeffs.nmax)
    l, U, dU, Uᵢ, dUᵢ = ringLayeredRadial(coeffs, r)

    εl = coeffs.ε[l]
    μl = coeffs.μ[l]
    kl = coeffs.k[l]

    Hr = Complex{T}(0.0)
    Hϑ = Complex{T}(0.0)
    for n in 1:(coeffs.nmax)
        Hr += n * (n + 1) * (U[n] / (μl * εl) - Uᵢ[n] / (μ * ε)) * P[n]
        Hϑ += (kl * dU[n] / (μl * εl) - k * dUᵢ[n] / (μ * ε)) * dP[n]
    end
    Hr /= im * ω * r^2
    Hϑ /= im * ω * r

    return convertSpherical2Cartesian(SVector{3,Complex{T}}(Hr, Hϑ, 0.0), point_sph)
end



"""
    scatteredfield(sphere::Sphere{<:Layered}, excitation::ElectricRingCurrent, coeffs::LayeredRingCoefficients, point, quantity::FarField; parameter::Parameter=Parameter())

Electric far-field scattered by the layered sphere, where the ring current is placed along the z-axis:
``r e^{jkr} E_φ → 1/ε Σₙ bₙ jⁿ⁺¹ dPₙ(cos ϑ)/dϑ``, since ``Ĥₙ(kr) → jⁿ⁺¹ e^{-jkr}``.

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Sphere{<:Layered},
    excitation::ElectricRingCurrent,
    coeffs::LayeredRingCoefficients{T},
    point,
    quantity::FarField;
    parameter::Parameter=Parameter(),
) where {T}

    point_sph = cart2sph(point) # [r ϑ φ]

    ε = coeffs.ε[coeffs.L + 1]

    _, dP = ringLegendre(cos(point_sph[2]), sin(point_sph[2]), coeffs.nmax)

    Eϕ = Complex{T}(0.0)
    for n in 1:(coeffs.nmax)
        Eϕ += coeffs.b[n] * im^(n + 1) * dP[n]
    end
    Eϕ /= ε

    return SVector{3,Complex{T}}(-Eϕ * sin(point_sph[3]), Eϕ * cos(point_sph[3]), 0.0) # convert to Cartesian representation
end



"""
    scatteredfield(sphere::Sphere{<:Layered}, excitation::MagneticRingCurrent, coeffs::LayeredRingCoefficients, point, quantity::FarField; parameter::Parameter=Parameter())

Electric far-field scattered by the layered sphere, where the ring current is placed along the z-axis. By duality (ε and
μ already exchanged by [`getFieldType`](@ref)): ``r e^{jkr} E_ϑ → -1/√(εμ) Σₙ bₙ jⁿ⁺¹ dPₙ(cos ϑ)/dϑ``.

The point and the returned field are in Cartesian coordinates.
"""
function scatteredfield(
    sphere::Sphere{<:Layered},
    excitation::MagneticRingCurrent,
    coeffs::LayeredRingCoefficients{T},
    point,
    quantity::FarField;
    parameter::Parameter=Parameter(),
) where {T}

    point_sph = cart2sph(point) # [r ϑ φ]

    ε = coeffs.ε[coeffs.L + 1]
    μ = coeffs.μ[coeffs.L + 1]

    _, dP = ringLegendre(cos(point_sph[2]), sin(point_sph[2]), coeffs.nmax)

    Eϑ = Complex{T}(0.0)
    for n in 1:(coeffs.nmax)
        Eϑ -= coeffs.b[n] * im^(n + 1) * dP[n]
    end
    Eϑ /= sqrt(ε * μ)

    return SVector{3,Complex{T}}(
        Eϑ * cos(point_sph[2]) * cos(point_sph[3]), Eϑ * cos(point_sph[2]) * sin(point_sph[3]), -Eϑ * sin(point_sph[2])
    ) # convert to Cartesian representation
end
