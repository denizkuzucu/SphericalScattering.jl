
"""
    field(excitation::ElectricRingCurrent, quantity::Field; parameter::Parameter=Parameter())

Compute the electric field radiated by an electric ring current at some position and orientation
"""
function scatteredfield(
    sphere::Union{Sphere{PEC},Sphere{<:Dielectric}}, excitation::RingCurrent, quantity::Field; parameter::Parameter=Parameter()
)

    T = typeof(excitation.frequency)

    excitation.orientation × excitation.center == SVector{3,T}(0, 0, 0) ||
        error("The ring current is not perpendicular to the sphere.")

    sqrt(norm(excitation.center)^2 + excitation.radius^2) > sphere.radius || error("The ring current has to be outside of the sphere.")

    F = zeros(SVector{3,Complex{T}}, size(quantity.locations))

    # --- distinguish electric/magnetic current
    fieldType, exc = getFieldType(excitation, quantity)
    sp = getSphere(sphere, excitation)

    # --- translate/rotate coordinates
    points = rotate(excitation, quantity.locations; inverse=true)

    p = progress(length(points))

    # --- compute field in Cartesian representation
    @tasks for ind in eachindex(points)
        F[ind] = scatteredfield(sp, exc, points[ind], fieldType; parameter=parameter)
        next!(p)
    end
    finish!(p)

    # --- rotate resulting field
    rotate!(excitation, F; inverse=false)

    return F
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

    μ = excitation.embedding.μ
    ε = excitation.embedding.ε

    eps = parameter.relativeAccuracy

    Eϕ = Complex{T}(0.0) # initialize
    δE = T(Inf)
    n = 0

    r = point_sph[1]

    kr = k * r
    kR = k * R
    ka = k * sphere.radius

    r <= sphere.radius && sphere isa Sphere{PEC} && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # inside the PEC sphere the field is 0
    r == T(0.0) && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # in the center of the sphere the electric field is 0

    inside = r < sphere.radius
    kd = wavenumber(sphere, excitation, r) # wavenumber inside the sphere (only used if inside)
    kdr = kd * r

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    try
        while δE > eps || n < 10
            n += 1                      # (for z0=0 the even expansion_coeff are 0)
            expansion_coeff = (2 * n + 1) / 2 / n / (n + 1) * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, dₙ = scatterCoeff(sphere, excitation, n, ka)

            ν = n + T(0.5)
            HkR = hankelh2(ν, kR) # Hankel function 2nd kind

            if inside # total field Jin (7.5.37) minus incident field
                εᵣ = sphere.boundary.filling.ε / excitation.embedding.ε
                radial = besselj(ν, kr) - dₙ / εᵣ * sqrt(kd / k) * besselj(ν, kdr)
            else # scattered field Jin (7.5.34); -cₙ: the prefactor has the opposite sign to Jin
                radial = -cₙ * hankelh2(ν, kr)
            end

            ΔE = expansion_coeff * HkR * radial * dnPl(cosϑ, n, 1)
            isodd(n) && (δE = abs(ΔE / Eϕ)) # relative change every second n (for z0=0 the even expansion_coeff are 0)

            Eϕ += ΔE
        end
    catch
        # print("did not converge: n=$n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    Eϕ *= I0 * sqrt(μ / ε) * k / sqrt(R * r) * sinϑ * sinθ / 2 * π * excitation.radius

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

    eps = parameter.relativeAccuracy

    Hr  = Complex{T}(0.0) # initialize
    Hϑ  = Complex{T}(0.0) # initialize
    δHr = T(Inf)
    n   = 0

    r = point_sph[1]

    kr = k * r
    kR = k * R
    ka = k * sphere.radius

    r <= sphere.radius && sphere isa Sphere{PEC} && return SVector{3,Complex{T}}(0.0, 0.0, 0.0) # inside the PEC sphere the field is 0

    inside = r < sphere.radius
    kd = wavenumber(sphere, excitation, r) # wavenumber inside the sphere (only used if inside)
    kdr = kd * r
    μᵣ = inside ? sphere.boundary.filling.μ / excitation.embedding.μ : one(T)

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    if r == T(0.0) # in the center of the sphere only n = 1 contributes: limit r -> 0
        _, d₁ = scatterCoeff(sphere, excitation, 1, ka)
        Hz = im * I0 * sinθ^2 * k * sqrt(π * kR / 8) * hankelh2(T(1.5), kR) * (1 - d₁)
        return SVector{3,Complex{T}}(0.0, 0.0, Hz)
    end

    try
        while δHr > eps || n < 10
            n += 1                       # (for z0=0 the even expansion_coeff are 0)
            expansion_coeff = (2 * n + 1) / 2 * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, dₙ = scatterCoeff(sphere, excitation, n, ka)

            ν = n + T(0.5)
            HkR = hankelh2(ν, kR) # Hankel function 2nd kind

            if inside # total field Jin (7.5.39) minus incident field; H = curl E / (-jωμ_d) gives the extra 1/μᵣ
                εᵣ      = sphere.boundary.filling.ε / excitation.embedding.ε
                t       = dₙ / (εᵣ * μᵣ) * sqrt(kd / k)
                radial  = besselj(ν, kr) - t * besselj(ν, kdr)
                dradial = ((n + 1) * besselj(ν, kr) - kr * besselj(ν + 1, kr)) - t * ((n + 1) * besselj(ν, kdr) - kdr * besselj(ν + 1, kdr))
            else # scattered field Jin (7.5.38); -cₙ: the prefactor has the opposite sign to Jin
                radial  = -cₙ * hankelh2(ν, kr)
                dradial = -cₙ * ((n + 1) * hankelh2(ν, kr) - kr * hankelh2(ν + 1, kr))
            end

            ΔHr = expansion_coeff * HkR * radial * Pl(cosϑ, n)
            ΔHϑ = expansion_coeff / n / (n + 1) * sqrt(R / r) * HkR * dradial * dnPl(cosϑ, n, 1) # dradial = d/dr (√r radial)

            isodd(n) && (δHr = abs(ΔHr / Hr)) # relative change every second n (for z0=0 the even expansion_coeff are 0)

            Hr += ΔHr
            Hϑ += ΔHϑ
        end
    catch
        # print("did not converge: n=$n\n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    Hr *= im * I0 * excitation.radius * sinθ * sqrt(r / R) / r / r * π / 2 #* μ / ε
    Hϑ *= -im * I0 * excitation.radius * sinϑ * sinθ / r / R * π / 2 #* μ / ε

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

    μ = excitation.embedding.μ
    ε = excitation.embedding.ε

    eps = parameter.relativeAccuracy

    Eϕ = Complex{T}(0.0) # initialize
    δE = T(Inf)
    n = 0

    kR = k * R
    ka = k * sphere.radius

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    try
        while δE > eps || n < 10
            n += 1                      # (for z0=0 the even expansion_coeff are 0)
            expansion_coeff = (2 * n + 1) / 2 / n / (n + 1) * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, _ = scatterCoeff(sphere, excitation, n, ka)

            HkR = hankelh2(n + T(0.5), kR) # Hankel function 2nd kind

            ΔE = expansion_coeff * -cₙ * HkR * im^(n + 1) * dnPl(cosϑ, n, 1) # -cₙ: the prefactor has the opposite sign to Jin
            isodd(n) && (δE = abs(ΔE / Eϕ)) # relative change every second n (for z0=0 the even expansion_coeff are 0)

            Eϕ += ΔE
        end
    catch
        # print("did not converge: n=$n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    Eϕ *= I0 * sqrt(μ / ε) * excitation.radius * sinθ * sinϑ * k * sqrt(π / 2 / k / R)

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

    eps = parameter.relativeAccuracy

    Eϑ = Complex{T}(0.0) # initialize
    δE = T(Inf)
    n = 0

    kR = k * R
    ka = k * sphere.radius

    sinθ = sin(θ)
    cosθ = cos(θ)
    sinϑ = sin(point_sph[2])
    cosϑ = cos(point_sph[2])

    try
        while δE > eps || n < 10
            n += 1                      # (for z0=0 the even expansion_coeff are 0)
            expansion_coeff = (2 * n + 1) / 2 / n / (n + 1) * dnPl(cosθ, n, 1) # variable part of expansion coefficients

            cₙ, _ = scatterCoeff(sphere, excitation, n, ka)

            HkR = hankelh2(n + T(0.5), kR) # Hankel function 2nd kind

            ΔE = expansion_coeff * -cₙ * HkR * im^(n + 1) * dnPl(cosϑ, n, 1) # -cₙ: the prefactor has the opposite sign to Jin
            isodd(n) && (δE = abs(ΔE / Eϑ)) # relative change every second n (for z0=0 the even expansion_coeff are 0)

            Eϑ += ΔE
        end
    catch
        # print("did not converge: n=$n") # if Hankel function throws overflow error -> result still agrees with small argument approximation (verified)
    end

    Eϑ *= -I0 * excitation.radius * sinθ * sinϑ * k * sqrt(π / 2 / k / R)

    return SVector{3,Complex{T}}(
        Eϑ * cos(point_sph[2]) * cos(point_sph[3]), Eϑ * cos(point_sph[2]) * sin(point_sph[3]), -Eϑ * sin(point_sph[2])
    ) # convert to Cartesian representation
end



"""
    scatterCoeff(sphere::Sphere{PEC}, excitation::ElectricRingCurrent, n::Int, ka)

Scattering coefficients for an electric ring current and a PEC sphere, Jin (7.5.35),
without the factor fₙ Ĥₙ(kr′): cₙ = -Ĵₙ(ka) / Ĥₙ(ka) and dₙ = 0 (no field inside).
"""
function scatterCoeff(sphere::Sphere{PEC}, excitation::ElectricRingCurrent, n::Int, ka)

    T = typeof(excitation.frequency)

    Jka = besselj(n + T(0.5), ka)  # Bessel function 1st kind
    Hka = hankelh2(n + T(0.5), ka) # Hankel function 2nd kind

    return -Jka / Hka, zero(Jka) # cₙ and dₙ
end



"""
    scatterCoeff(sphere::Sphere{PEC}, excitation::MagneticRingCurrent, n::Int, ka)

Scattering coefficients for a magnetic ring current and a PEC sphere, the dual of Jin (7.5.35),
without the factor fₙ Ĥₙ(kr′): cₙ = -Ĵₙ′(ka) / Ĥₙ′(ka) and dₙ = 0 (no field inside).
"""
function scatterCoeff(sphere::Sphere{PEC}, excitation::MagneticRingCurrent, n::Int, ka)

    T = typeof(excitation.frequency)

    Jka = (n + 1) * besselj(n + T(0.5), ka) - ka * besselj(n + T(1.5), ka)  # derivative spherical Bessel function 1st kind (without sqrt factor)
    Hka = (n + 1) * hankelh2(n + T(0.5), ka) - ka * hankelh2(n + T(1.5), ka) # derivative spherical Hankel function 2nd kind (without sqrt factor)

    return -Jka / Hka, zero(Jka) # cₙ and dₙ
end



"""
    scatterCoeff(sphere::Sphere{<:Dielectric}, excitation::RingCurrent, n::Int, ka)

Scattering coefficients for an electric ring current and a dielectric sphere, Jin (7.5.41)-(7.5.42),
without the factor fₙ Ĥₙ(kr′).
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
