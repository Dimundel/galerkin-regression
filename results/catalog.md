# Equations from eleven course projects

Each row summarizes ten test trials. Entries count exact support recoveries under repetition → deletion at the same states. Coverage counts the distinct active terms disabled at least once, divided by the number of active terms. Each model links to the source used to construct the local experiment.

[Full equations, assumptions, features and URLs](catalog.csv)

## 1. Ivan Papay

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Navier–Stokes, 2D](https://github.com/papayiv/NavieStocks_project/blob/66eb7bc73cd802a3249c058ad69fc59a95fbd807/navier_stokes_tree.py) | ∂ₜu = −(u·∇)u − ∇p/ρ + νΔu + g, div u=0 | 2/4 | 10 → 10 | 10 → 10 | 10 → 10 |

## 2. Altay Eynullaev

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Navier–Stokes, 3D](https://github.com/Chessmatus/navie-stocks-aero/blob/378f53ba643946c77a8ec62c28f0ce7b8c3bc0fe/README.md) | ∂ₜu = −(u·∇)u − ∇p/ρ + νΔu, div u=0 | 3/3 | 10 → 10 | 10 → 10 | 10 → 10 |

## 3. Vadim (KasiukVadim)

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Maxwell displacement field](https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/maxwell.py) | Dₜ = curl H | 2/2 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Maxwell magnetic field](https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/maxwell.py) | Hₜ = −curl(D/ε) | 2/2 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Reader coil current](https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/coupling.py) | L Ī′ = (V_in−R₁I₁−U₁, −R₂I₂−U₂), y=I₁′ | 5/5 | 9 → 9 | 8 → 7 | 9 → 9 |
| [Tag coil current](https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/coupling.py) | L Ī′ = (V_in−R₁I₁−U₁, −R₂I₂−U₂), y=I₂′ | 4/5 | 0 → 0 | 0 → 0 | 0 → 0 |
| [Capacitor voltage](https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/coupling.py) | Uᵢ′ = Iᵢ/Cᵢ | 1/1 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Mie sphere](https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/scattering.py) | Q = (2/x²) Σₙ(2n+1)(&#124;aₙ&#124;²+&#124;bₙ&#124;²) | 1/2 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Rayleigh sphere](https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/scattering.py) | Q = (8/3)x⁴&#124;(m²−1)/(m²+2)&#124;² | 0/1 | 0 → 3 | 5 → 8 | 2 → 5 |

## 4. Gleb Karpeev

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Maxwell electric field](https://github.com/gkarpeev/maxwell/blob/b88901cc688be82a7de1716ef428026a33e4c7db/README.md) | ∂ₜe = (c/εᵣ) curl h | 1/1 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Maxwell magnetic field](https://github.com/gkarpeev/maxwell/blob/b88901cc688be82a7de1716ef428026a33e4c7db/README.md) | ∂ₜh = −c curl e | 1/1 | 9 → 10 | 10 → 10 | 10 → 10 |

## 5. Ilya Stepanov

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Damped spring](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | q̈=−ω²q−2ζωq̇ | 2/2 | 0 → 7 | 8 → 8 | 2 → 7 |
| [Undamped spring](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | q̈=−ω²q | 0/1 | 0 → 6 | 10 → 10 | 1 → 6 |
| [Planar pendulum](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | θ̈=−ω₀² sin θ−γθ̇ | 2/2 | 0 → 4 | 8 → 9 | 3 → 5 |
| [Spherical pendulum](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | r̈=g−r(g·r+&#124;v&#124;²)/L²−γv | 3/4 | 10 → 10 | 8 → 8 | 10 → 10 |
| [Elastic pendulum](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | r̈=−ω²(&#124;r&#124;−l₀)r/&#124;r&#124;−g e_z−γv | 3/4 | 5 → 5 | 1 → 1 | 6 → 5 |
| [Linearized elastic pendulum](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | ẍ,ÿ: −(g/l)rⱼ−γvⱼ; z̈=−ω²(z+l)−γv_z | 3/4 | 0 → 0 | 0 → 0 | 0 → 0 |
| [Coupled Wilberforce pendulum](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | z̈=−(kz+εθ/2)/m−γż; θ̈=−(δθ+εz/2)/I−γθ̇ | 4/5 | 10 → 10 | 7 → 6 | 10 → 10 |
| [Uncoupled Wilberforce pendulum](https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py) | z̈=−kz/m−γż; θ̈=−δθ/I−γθ̇ | 2/3 | 9 → 9 | 8 → 8 | 9 → 9 |

## 6. Vladislav Minashkin

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Series RLC circuit, integer-order elements](https://github.com/minashkinvladislav/RLC.lab/blob/662dc58f8c86b44a7101105006da92dee021d41c/README.md) | Z=R+iωL+1/(iωC) | 3/3 | 6 → 10 | 0 → 0 | 10 → 10 |
| [Series RLC circuit, fractional elements](https://github.com/minashkinvladislav/RLC.lab/blob/662dc58f8c86b44a7101105006da92dee021d41c/README.md) | Z=R+L(iω)ᵝ+1/[Q(iω)ᵅ] | 3/3 | 9 → 10 | 10 → 10 | 10 → 10 |

## 7. Mukhammadsharif Nabiev

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Yeoh, N=1](https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py) | W=C₁d | 1/1 | 0 → 1 | 5 → 6 | 0 → 0 |
| [Yeoh, N=2](https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py) | W=C₁d+C₂d² | 1/2 | 0 → 0 | 3 → 4 | 0 → 0 |
| [Yeoh, N=3](https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py) | W=C₁d+C₂d²+C₃d³ | 2/3 | 0 → 0 | 0 → 1 | 0 → 0 |
| [Yeoh, N=1, volumetric term](https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py) | W=C₁d+D₁(J−1)² | 2/2 | 0 → 1 | 2 → 3 | 0 → 1 |
| [Yeoh, N=2, volumetric term](https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py) | W=C₁d+C₂d²+D₁(J−1)² | 2/3 | 0 → 0 | 1 → 1 | 0 → 2 |
| [Yeoh, N=3, volumetric term](https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py) | W=C₁d+C₂d²+C₃d³+D₁(J−1)² | 2/4 | 0 → 0 | 0 → 1 | 0 → 0 |
| [Ogden, M=2](https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py) | W=(μ₁/α₁)S(α₁)+(μ₂/α₂)S(α₂) | 2/2 | 0 → 0 | 0 → 1 | 0 → 1 |

## 8. Vladislav Meshkov

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Driven wave](https://github.com/VseMeshkov/WavePropagation/blob/b3a232ae339cb9d8ca98d08676c8a2de94e0b4d4/README.md) | uₜₜ = c₀² Δu + f | 2/2 | 10 → 10 | 10 → 9 | 10 → 10 |
| [Wave, homogeneous medium](https://github.com/VseMeshkov/WavePropagation/blob/b3a232ae339cb9d8ca98d08676c8a2de94e0b4d4/wave_data_loader.py) | uₜₜ = c₀² Δu | 1/1 | 10 → 10 | 10 → 9 | 10 → 10 |
| [Wave, heterogeneous medium](https://github.com/VseMeshkov/WavePropagation/blob/b3a232ae339cb9d8ca98d08676c8a2de94e0b4d4/wave_data_loader.py) | uₜₜ = c₀²(1 + G/2)² Δu | 2/2 | 10 → 10 | 9 → 9 | 10 → 10 |

## 9. Denis Rubtsov

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Membrane, lossless, free](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | uₜₜ=c²Δu | 1/1 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Membrane, lossless, driven](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | uₜₜ=c²Δu+f | 1/2 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Membrane, loss, free](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | uₜₜ=c²Δu−2γuₜ | 2/2 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Membrane, loss, driven](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | uₜₜ=c²Δu−2γuₜ+f | 3/3 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Heat, lossless, free](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | θₜ=αΔθ | 1/1 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Heat, lossless, driven](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | θₜ=αΔθ+s | 1/2 | 10 → 10 | 9 → 9 | 10 → 10 |
| [Heat, loss, free](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | θₜ=αΔθ−βθ | 2/2 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Heat, loss, driven](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) | θₜ=αΔθ−βθ+s | 2/3 | 10 → 10 | 10 → 10 | 10 → 10 |

## 10. Fedor Sobolevsky

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Acoustic pressure](https://github.com/Chessmatus/navie-stocks-aero/blob/378f53ba643946c77a8ec62c28f0ce7b8c3bc0fe/lab03/vendor/lab1_sobolevsky.ipynb) | pₜ=−K(uₓ+vᵧ) | 2/2 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Acoustic velocity](https://github.com/Chessmatus/navie-stocks-aero/blob/378f53ba643946c77a8ec62c28f0ce7b8c3bc0fe/lab03/vendor/lab1_sobolevsky.ipynb) | (vⱼ)ₜ=−∂ⱼp/ρ, j=x,y | 1/1 | 10 → 10 | 10 → 10 | 10 → 10 |

## 11. Dmitry Vasilenko

| Source | Equation | Coverage | Ridge | Lasso | STLSQ |
|:--|:--|--:|--:|--:|--:|
| [Euler mass balance](https://github.com/Dimundel/euler-quadrants-lab/blob/d43463ac675954ae04ce90121a4490b292011445/src/euler_lab/solver.py#L65-L81) | ρₜ = −div(ρu) | 1/2 | 9 → 10 | 9 → 8 | 10 → 10 |
| [Euler momentum balance](https://github.com/Dimundel/euler-quadrants-lab/blob/d43463ac675954ae04ce90121a4490b292011445/src/euler_lab/solver.py#L65-L81) | (ρuᵢ)ₜ = −div(ρuᵢu) − ∂ᵢp | 2/3 | 10 → 10 | 10 → 10 | 10 → 10 |
| [Euler energy balance](https://github.com/Dimundel/euler-quadrants-lab/blob/d43463ac675954ae04ce90121a4490b292011445/src/euler_lab/solver.py#L65-L81) | Eₜ = −div[(E+p)u] | 4/4 | 8 → 8 | 6 → 6 | 10 → 10 |
