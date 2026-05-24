import os
import hashlib
import hmac
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.backends import default_backend


class EncryptionManager:
    def __init__(self):
        self._rsa_private_key = None
        self._rsa_public_key = None
        self._aes_key = None
        self._peer_public_key = None

    def generate_rsa_keypair(self, key_size=2048):
        self._rsa_private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=key_size,
            backend=default_backend()
        )
        self._rsa_public_key = self._rsa_private_key.public_key()
        return self._rsa_public_key

    def get_public_key_bytes(self):
        if self._rsa_public_key is None:
            self.generate_rsa_keypair()
        return self._rsa_public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        )

    def load_peer_public_key(self, public_key_bytes):
        self._peer_public_key = serialization.load_pem_public_key(
            public_key_bytes,
            backend=default_backend()
        )

    def generate_aes_key(self):
        self._aes_key = AESGCM.generate_key(bit_length=256)
        return self._aes_key

    def encrypt_aes_key_with_rsa(self, aes_key=None, peer_public_key=None):
        key = aes_key if aes_key is not None else self._aes_key
        pub_key = peer_public_key if peer_public_key is not None else self._peer_public_key
        if key is None or pub_key is None:
            raise ValueError("AES key and peer public key must be set")
        return pub_key.encrypt(
            key,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None
            )
        )

    def decrypt_aes_key_with_rsa(self, encrypted_aes_key):
        if self._rsa_private_key is None:
            raise ValueError("RSA private key must be set")
        return self._rsa_private_key.decrypt(
            encrypted_aes_key,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None
            )
        )

    def encrypt_data(self, plaintext, associated_data=b""):
        if self._aes_key is None:
            self.generate_aes_key()
        aesgcm = AESGCM(self._aes_key)
        nonce = os.urandom(12)
        ciphertext = aesgcm.encrypt(nonce, plaintext, associated_data)
        return ciphertext, nonce

    def decrypt_data(self, ciphertext, nonce, associated_data=b"", aes_key=None):
        key = aes_key if aes_key is not None else self._aes_key
        if key is None:
            raise ValueError("AES key must be set")
        aesgcm = AESGCM(key)
        return aesgcm.decrypt(nonce, ciphertext, associated_data)

    def set_aes_key(self, aes_key):
        self._aes_key = aes_key

    def get_aes_key(self):
        return self._aes_key

    @staticmethod
    def compute_hash(data):
        if isinstance(data, str):
            data = data.encode('utf-8')
        return hashlib.sha256(data).digest()

    @staticmethod
    def compute_hmac(key, data):
        return hmac.new(key, data, hashlib.sha256).digest()

    def sign_data(self, data):
        if self._rsa_private_key is None:
            raise ValueError("RSA private key must be set")
        if isinstance(data, str):
            data = data.encode('utf-8')
        return self._rsa_private_key.sign(
            data,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )

    def verify_signature(self, data, signature, public_key=None):
        pub_key = public_key if public_key is not None else self._peer_public_key
        if pub_key is None:
            raise ValueError("Public key must be set")
        if isinstance(data, str):
            data = data.encode('utf-8')
        try:
            pub_key.verify(
                signature,
                data,
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.MAX_LENGTH
                ),
                hashes.SHA256()
            )
            return True
        except Exception:
            return False
