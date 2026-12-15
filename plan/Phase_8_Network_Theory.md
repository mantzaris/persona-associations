# Phase 8 network theory

## A graph on associations

For a fixed checkpoint and vocabulary, A_ij is an unconditional native terminated-word event probability. The remaining probability is an observed complement. D_ij = sqrt(A_ij,AB) − sqrt(A_ij,BA) uses the same six factual exchanges in different orders. A first-order edge (i,j) becomes a node in a second graph. Two such nodes can couple across families even when their four words are distinct. A line graph connects by shared endpoint incidence alone.

Let independently worded F-by-p matrices X and Y be centered across training families within each wording. The symmetric cross moment C=(XᵀY+YᵀX)/[2(F−1)] estimates the symmetric covariance common to both measurements under conditionally independent mean-zero rewrite errors. Correlated stylistic errors and interactions of context with checkpoint violate this stronger measurement interpretation. With M=(X+Y)/2 and N=(X−Y)/2, C=(MᵀM−NᵀN)/(F−1). Its positive and negative inertia are individually at most F−1, by the min-max principle applied on the orthogonal complements of the row spaces. Rank is at most 2(F−1). Cross-covariance, its variance-normalized form, precision coefficients and uncentered agreement have different units and meanings. Normalizing C by pooled within-wording variances bounds each coefficient in absolute value by one through Cauchy-Schwarz.

## Prediction and identifiability

Stack labeled source observations from the two wordings in S, with oppositely worded responses restricted to T as training targets. For squared error plus λ times squared Frobenius norm, differentiation gives (X_SᵀX_S+λI)B=X_SᵀY_T. Thus a predictor using pooled within-wording source covariance and matched cross-wording cross-covariance is exactly ridge under the same centering and scaling. An indefinite cross-wording source block cannot in general serve as a convex squared-loss Hessian. A sparse selection of links, signed modules and geometry-matched randomizations test what the graph adds.

A source transformation may depend on training data and current permitted source values. An anonymous target preprocessing map must be odd under sign reversal. Removing a training-estimated *direction* u by y−u(uᵀy) is odd. Subtracting a signed correct-family target mean before revealing the two anonymous orientations can encode the unknown answer. After removing nuisance subspaces U,V only the bilinear restriction (I−P_U)C(I−P_V) is identifiable from residuals. Predictable variation aligned with a nuisance span is inseparable from that span using these measurements.

## Pooling, projection and sparse observation

For positive normalized weights w, cancelling signs decrease |ΣwD|/Σw|D|. A zero denominator describes a silent group. The identity ΣwD²−(ΣwD)²=Σw(D−ΣwD)² quantifies lost within-group energy. Preservation of neutral probabilities alone does not bound perturbation loss.

For iid Gaussian R with entries N(0,1/d), E⟨Rx,Ry⟩=⟨x,y⟩. Isserlis' identity gives variance (‖x‖²‖y‖²+⟨x,y⟩²)/d. Conditional on nonzero vectors and cosine ρ, normalize them and rotate into the orthogonal sum and difference directions. The score has the sign of (1+ρ)U−(1−ρ)V, for independent chi-squares U,V with d degrees of freedom. Since U/(U+V) is Beta(d/2,d/2), the probability of a positive score is I_((1+ρ)/2)(d/2,d/2). Substitute |ρ| for sign preservation. At d=1 this is the angular random-hyperplane law. These are applications of standard geometry. They require neither intrinsic dimension d nor accurate reconstruction.

For any observed coordinate set J, sign is certified if |⟨x_J,y_J⟩| exceeds ‖x_Jᶜ‖‖y_Jᶜ‖. No arbitrary omitted signal can reverse it under that bound. If k influential coordinates are fixed among p, uniformly measuring m distinct coordinates misses all k with probability choose(p−k,m)/choose(p,m). High within-family concentration need not imply a transferable probe set. For a predictor B subject to link deletion E and source noise δ, prediction error is bounded by ‖x‖‖E‖op+‖δ‖(‖B‖op+‖E‖op). The change in unnormalized decision margin is bounded by that quantity times the target norm; add a target-noise term if present.

## Transfer and incomplete rows

In training-whitened source coordinates the best squared-loss rank-r map is the truncated SVD of the fitted cross moment (restricted to identifiable source directions). Its tail singular energies are lost predictable squared signal. Paired prediction can succeed in different coordinate bases. A shared generic order direction can suffice, so cross-model family identification and mismatched pairs are necessary controls.

Rows total one only after including the complement. The sign of a named difference cannot identify which excluded word gained probability. A temperature model on the observed categories treats the complement as a lump. Exponentiating that lump generally differs from exponentiating the unknown individual probabilities before summation. The resulting fit is a coarse-grained competitor. Coupling of named events can reflect redistribution constrained by the row sum. Cross-row, endpoint-disjoint replication and independent block projections test this possibility without identifying the omitted distribution.
