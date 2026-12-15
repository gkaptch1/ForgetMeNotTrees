//! ECVRF-EDWARDS25519-SHA512-TAI (RFC 9381 §5, ciphersuite `0x03`) — the
//! verifiable random function that turns an identity into its
//! per-bucket labels.
//!
//! Every label stored in the forest is `proof_to_hash(prove(sk, α))[..16]`
//! for `α = id ‖ bucket` (see [`bucket_alpha`]). The server holds `sk`;
//! clients hold only the public key from the manifest/snapshot and check
//! the 80-byte proof `π` that accompanies every label a proof mentions.
//! Auditors never see `α`, so labels of one identity in different buckets
//! are unlinkable to them; inside one bucket an identity's updates share a
//! label, and that within-bucket linkability is accepted.
//!
//! This is the suite `akd` (WhatsApp's library) uses, implemented directly
//! on `curve25519-dalek` so the crate carries no VRF wrapper dependency.
//! Pinned by the RFC 9381 Appendix B.3 vectors in the tests below.

use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
use curve25519_dalek::edwards::{CompressedEdwardsY, EdwardsPoint};
use curve25519_dalek::scalar::Scalar;
use curve25519_dalek::traits::IsIdentity;
use sha2::{Digest, Sha512};

/// RFC 9381 §5.5 ciphersuite string for ECVRF-EDWARDS25519-SHA512-TAI.
const SUITE: u8 = 0x03;
/// Challenge length in bytes (`cLen`).
const C_LEN: usize = 16;
/// Encoded proof length: point(32) ‖ c(16) ‖ s(32).
pub const PROOF_LEN: usize = 80;
/// Length of the label an (identity, bucket) pair maps to (the store's `LABEL_LEN`).
pub const LABEL_LEN: usize = 16;

/// The 32-byte VRF secret (RFC 8032 style seed; the scalar is derived).
#[derive(Clone)]
pub struct SecretKey {
    seed: [u8; 32],
    /// Clamped secret scalar `x`.
    x: Scalar,
    /// `hashed_sk[32..64]`, the nonce-generation half.
    nonce_key: [u8; 32],
    /// `Y = x·B`, compressed.
    pk: PublicKey,
}

impl std::fmt::Debug for SecretKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecretKey").field("pk", &self.pk).finish_non_exhaustive()
    }
}

/// The 32-byte compressed public key `Y`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct PublicKey(pub [u8; 32]);

/// An 80-byte proof `π = Γ ‖ c ‖ s`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Proof(pub [u8; PROOF_LEN]);

impl SecretKey {
    /// Derive the key pair from a 32-byte seed (RFC 8032 §5.1.5).
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let h: [u8; 64] = Sha512::digest(seed).into();
        let mut clamped = [0u8; 32];
        clamped.copy_from_slice(&h[..32]);
        clamped[0] &= 248;
        clamped[31] &= 127;
        clamped[31] |= 64;
        let x = Scalar::from_bytes_mod_order(clamped);
        let mut nonce_key = [0u8; 32];
        nonce_key.copy_from_slice(&h[32..]);
        let pk = PublicKey((x * ED25519_BASEPOINT_POINT).compress().to_bytes());
        SecretKey { seed, x, nonce_key, pk }
    }

    pub fn seed(&self) -> &[u8; 32] {
        &self.seed
    }

    /// Derive a secret from a tag and a numeric seed —
    /// `blake3(tag ‖ seed:u64le)` — for tools whose whole run is keyed by
    /// one seed (the load generator, the profiler), so a store built by
    /// one invocation opens under the next.
    pub fn derive(tag: &[u8], seed: u64) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(tag);
        h.update(&seed.to_le_bytes());
        Self::from_seed(*h.finalize().as_bytes())
    }

    /// Parse a 64-hex-character seed.
    pub fn from_hex(text: &str) -> Result<Self, String> {
        let text = text.trim();
        if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("VRF secret must be 64 hex characters (32 bytes)".into());
        }
        let mut seed = [0u8; 32];
        for (i, b) in seed.iter_mut().enumerate() {
            *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|e| e.to_string())?;
        }
        Ok(Self::from_seed(seed))
    }

    /// The seed as 64 lowercase hex characters — the on-disk form.
    pub fn to_hex(&self) -> String {
        self.seed.iter().map(|b| format!("{b:02x}")).collect()
    }

    pub fn public_key(&self) -> PublicKey {
        self.pk
    }

    /// RFC 9381 §5.1: `π` for the input `alpha`.
    pub fn prove(&self, alpha: &[u8]) -> Proof {
        let y_bytes = self.pk.0;
        let h_point = encode_to_curve(&y_bytes, alpha);
        let h_bytes = h_point.compress().to_bytes();
        let gamma = self.x * h_point;
        // §5.4.2.2: k = SHA-512(hashed_sk[32..64] ‖ H) mod q.
        let k_wide: [u8; 64] = Sha512::new()
            .chain_update(self.nonce_key)
            .chain_update(h_bytes)
            .finalize()
            .into();
        let k = Scalar::from_bytes_mod_order_wide(&k_wide);
        let u = k * ED25519_BASEPOINT_POINT;
        let v = k * h_point;
        let gamma_bytes = gamma.compress().to_bytes();
        let c = challenge(&y_bytes, &h_bytes, &gamma_bytes, &u.compress().to_bytes(), &v.compress().to_bytes());
        let s = k + c * self.x;
        let mut out = [0u8; PROOF_LEN];
        out[..32].copy_from_slice(&gamma_bytes);
        out[32..48].copy_from_slice(&c.to_bytes()[..C_LEN]);
        out[48..].copy_from_slice(&s.to_bytes());
        Proof(out)
    }

    /// Prove and hash in one step: the label for `alpha`.
    pub fn label(&self, alpha: &[u8]) -> ([u8; LABEL_LEN], Proof) {
        let proof = self.prove(alpha);
        (label16(&proof_to_hash(&proof).expect("own proof decodes")), proof)
    }
}

impl PublicKey {
    /// RFC 9381 §5.3: check `π` against `alpha` and return `beta` (the
    /// 64-byte VRF output) if it verifies.
    pub fn verify(&self, alpha: &[u8], proof: &Proof) -> Option<[u8; 64]> {
        let y = CompressedEdwardsY(self.0).decompress()?;
        // §5.6.1 validate_key: reject small-order keys.
        if y.is_small_order() {
            return None;
        }
        let (gamma, c, s) = decode_proof(proof)?;
        let h_point = encode_to_curve(&self.0, alpha);
        let h_bytes = h_point.compress().to_bytes();
        // U = s·B − c·Y ; V = s·H − c·Γ  (public data: variable time is fine).
        let u = EdwardsPoint::vartime_double_scalar_mul_basepoint(&(-c), &y, &s);
        let v = s * h_point - c * gamma;
        let c2 = challenge(&self.0, &h_bytes, &proof.0[..32].try_into().unwrap(), &u.compress().to_bytes(), &v.compress().to_bytes());
        if c != c2 {
            return None;
        }
        Some(beta(&gamma))
    }

    /// Verify and truncate: the label `π` proves for `alpha`, if valid.
    pub fn verify_label(&self, alpha: &[u8], proof: &Proof) -> Option<[u8; LABEL_LEN]> {
        self.verify(alpha, proof).map(|b| label16(&b))
    }
}

/// RFC 9381 §5.2: `beta` from a proof, without checking it (the server's
/// own proofs, or after `verify`).
fn proof_to_hash(proof: &Proof) -> Option<[u8; 64]> {
    let (gamma, _, _) = decode_proof(proof)?;
    Some(beta(&gamma))
}

/// The 16-byte label a 64-byte VRF output maps to.
#[inline]
fn label16(beta: &[u8; 64]) -> [u8; LABEL_LEN] {
    let mut out = [0u8; LABEL_LEN];
    out.copy_from_slice(&beta[..LABEL_LEN]);
    out
}

fn beta(gamma: &EdwardsPoint) -> [u8; 64] {
    Sha512::new()
        .chain_update([SUITE, 0x03])
        .chain_update(gamma.mul_by_cofactor().compress().to_bytes())
        .chain_update([0x00])
        .finalize()
        .into()
}

/// §5.4.4 decode_proof: `Γ` must decompress, `s` must be canonical.
fn decode_proof(proof: &Proof) -> Option<(EdwardsPoint, Scalar, Scalar)> {
    let gamma = CompressedEdwardsY(proof.0[..32].try_into().unwrap()).decompress()?;
    let mut c_bytes = [0u8; 32];
    c_bytes[..C_LEN].copy_from_slice(&proof.0[32..48]);
    let c = Scalar::from_canonical_bytes(c_bytes).into_option()?;
    let s = Scalar::from_canonical_bytes(proof.0[48..].try_into().unwrap()).into_option()?;
    Some((gamma, c, s))
}

/// §5.4.1.1 try-and-increment, salt = the public key string.
fn encode_to_curve(pk: &[u8; 32], alpha: &[u8]) -> EdwardsPoint {
    for ctr in 0u8..=255 {
        let hash: [u8; 64] = Sha512::new()
            .chain_update([SUITE, 0x01])
            .chain_update(pk)
            .chain_update(alpha)
            .chain_update([ctr, 0x00])
            .finalize()
            .into();
        if let Some(p) = CompressedEdwardsY(hash[..32].try_into().unwrap()).decompress() {
            let p = p.mul_by_cofactor();
            if !p.is_identity() {
                return p;
            }
        }
    }
    unreachable!("try-and-increment failed 256 times: probability 2^-256")
}

/// §5.4.3 challenge over (Y, H, Γ, U, V), truncated to `cLen` bytes.
fn challenge(y: &[u8; 32], h: &[u8; 32], gamma: &[u8; 32], u: &[u8; 32], v: &[u8; 32]) -> Scalar {
    let hash: [u8; 64] = Sha512::new()
        .chain_update([SUITE, 0x02])
        .chain_update(y)
        .chain_update(h)
        .chain_update(gamma)
        .chain_update(u)
        .chain_update(v)
        .chain_update([0x00])
        .finalize()
        .into();
    let mut c = [0u8; 32];
    c[..C_LEN].copy_from_slice(&hash[..C_LEN]);
    Scalar::from_bytes_mod_order(c)
}

/// The VRF input of every update of `id` whose commit lands in leaf-bucket
/// `bucket`: `id(16) ‖ bucket:u64be` (24 bytes).
///
/// The key is single-purpose: these are the only inputs it ever signs. A
/// future second use of it must add a domain byte, so its inputs cannot
/// collide with these.
pub fn bucket_alpha(id: &[u8; 16], bucket: u64) -> [u8; 24] {
    let mut a = [0u8; 24];
    a[..16].copy_from_slice(id);
    a[16..].copy_from_slice(&bucket.to_be_bytes());
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }
    fn arr32(s: &str) -> [u8; 32] {
        hex(s).try_into().unwrap()
    }

    /// RFC 9381 Appendix B.3, examples 16–18 (ECVRF-EDWARDS25519-SHA512-TAI).
    const VECTORS: [(&str, &str, &str, &str, &str, &str, &str); 3] = [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "91bbed02a99461df1ad4c6564a5f5d829d0b90cfc7903e7a5797bd658abf3318",
            "aef27c725be964c6a9bf4c45ca8e35df258c1878b838f37d9975523f09034071",
            "8657106690b5526245a92b003bb079ccd1a92130477671f6fc01ad16f26f723f26f8a57ccaed74ee1b190bed1f479d9727d2d0f9b005a6e456a35d4fb0daab1268a1b0db10836d9826a528ca76567805",
            "90cf1df3b703cce59e2a35b925d411164068269d7b2d29f3301c03dd757876ff66b71dda49d2de59d03450451af026798e8f81cd2e333de5cdf4f3e140fdd8ae",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "5b659fc3d4e9263fd9a4ed1d022d75eaacc20df5e09f9ea937502396598dc551",
            "1dcb0a4821a2c48bf53548228b7f170962988f6d12f5439f31987ef41f034ab3",
            "f3141cd382dc42909d19ec5110469e4feae18300e94f304590abdced48aed5933bf0864a62558b3ed7f2fea45c92a465301b3bbf5e3e54ddf2d935be3b67926da3ef39226bbc355bdc9850112c8f4b02",
            "eb4440665d3891d668e7e0fcaf587f1b4bd7fbfe99d0eb2211ccec90496310eb5e33821bc613efb94db5e5b54c70a848a0bef4553a41befc57663b56373a5031",
        ),
        (
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            "af82",
            "bf4339376f5542811de615e3313d2b36f6f53c0acfebb482159711201192576a",
            "2bae73e15a64042fcebf062abe7e432b2eca6744f3e8265bc38e009cd577ecd5",
            "9bc0f79119cc5604bf02d23b4caede71393cedfbb191434dd016d30177ccbf8096bb474e53895c362d8628ee9f9ea3c0e52c7a5c691b6c18c9979866568add7a2d41b00b05081ed0f58ee5e31b3a970e",
            "645427e5d00c62a23fb703732fa5d892940935942101e456ecca7bb217c61c452118fec1219202a0edcf038bb6373241578be7217ba85a2687f7a0310b2df19f",
        ),
    ];

    #[test]
    fn rfc9381_b3_vectors() {
        for (sk, pk, alpha, h, u, pi, beta_hex) in VECTORS {
            let sk = SecretKey::from_seed(arr32(sk));
            assert_eq!(sk.public_key().0, arr32(pk), "public key");
            let alpha = hex(alpha);
            assert_eq!(encode_to_curve(&sk.public_key().0, &alpha).compress().to_bytes(), arr32(h), "H");
            let proof = sk.prove(&alpha);
            assert_eq!(proof.0.to_vec(), hex(pi), "pi");
            // U = k·B is the fourth point of the challenge; recover it from
            // the verifier's side to pin the nonce derivation too.
            let (gamma, c, s) = decode_proof(&proof).unwrap();
            let y = CompressedEdwardsY(sk.public_key().0).decompress().unwrap();
            let u_pt = EdwardsPoint::vartime_double_scalar_mul_basepoint(&(-c), &y, &s);
            assert_eq!(u_pt.compress().to_bytes(), arr32(u), "U");
            let _ = gamma;
            let beta_bytes = sk.public_key().verify(&alpha, &proof).expect("verifies");
            assert_eq!(beta_bytes.to_vec(), hex(beta_hex), "beta");
            assert_eq!(proof_to_hash(&proof).unwrap(), beta_bytes);
        }
    }

    #[test]
    fn tampering_is_rejected() {
        let sk = SecretKey::from_seed([7u8; 32]);
        let pk = sk.public_key();
        let alpha = bucket_alpha(&[1u8; 16], 3);
        let proof = sk.prove(&alpha);
        assert!(pk.verify(&alpha, &proof).is_some());
        for pos in [0usize, 31, 32, 47, 48, 79] {
            let mut bad = proof;
            bad.0[pos] ^= 0x01;
            assert!(pk.verify(&alpha, &bad).is_none(), "flipped byte {pos} accepted");
        }
        // Wrong input, wrong key.
        assert!(pk.verify(&bucket_alpha(&[1u8; 16], 4), &proof).is_none());
        assert!(SecretKey::from_seed([8u8; 32]).public_key().verify(&alpha, &proof).is_none());
    }

    #[test]
    fn labels_are_deterministic_and_distinct() {
        let sk = SecretKey::from_seed([9u8; 32]);
        let id = [0xABu8; 16];
        let (l1, p1) = sk.label(&bucket_alpha(&id, 0));
        let (l1b, p1b) = sk.label(&bucket_alpha(&id, 0));
        assert_eq!((l1, p1), (l1b, p1b));
        let (l2, _) = sk.label(&bucket_alpha(&id, 1));
        let mut other = id;
        other[3] ^= 1;
        let (l3, _) = sk.label(&bucket_alpha(&other, 0));
        assert_ne!(l1, l2);
        assert_ne!(l1, l3);
        assert_eq!(sk.public_key().verify_label(&bucket_alpha(&id, 0), &p1), Some(l1));
    }

    /// One label per (identity, bucket): stable inside a bucket, different
    /// across buckets and identities, and a proof for one bucket does not
    /// verify for another.
    #[test]
    fn bucket_labels_differ_per_bucket_and_reject_tampering() {
        let sk = SecretKey::from_seed([11u8; 32]);
        let pk = sk.public_key();
        let id = [0x5Au8; 16];
        let (l0, p0) = sk.label(&bucket_alpha(&id, 0));
        assert_eq!(sk.label(&bucket_alpha(&id, 0)), (l0, p0));
        let (l1, p1) = sk.label(&bucket_alpha(&id, 1));
        assert_ne!(l0, l1);
        let mut other = id;
        other[0] ^= 1;
        assert_ne!(sk.label(&bucket_alpha(&other, 0)).0, l0);
        assert_eq!(pk.verify_label(&bucket_alpha(&id, 0), &p0), Some(l0));
        assert_eq!(pk.verify_label(&bucket_alpha(&id, 1), &p1), Some(l1));
        assert!(pk.verify_label(&bucket_alpha(&id, 1), &p0).is_none(), "bucket 0's proof verified for bucket 1");
        assert!(pk.verify_label(&bucket_alpha(&other, 0), &p0).is_none(), "proof verified for another identity");
        for pos in [0usize, 31, 32, 47, 48, 79] {
            let mut bad = p0;
            bad.0[pos] ^= 0x01;
            assert!(pk.verify_label(&bucket_alpha(&id, 0), &bad).is_none(), "flipped byte {pos} accepted");
        }
    }
}
