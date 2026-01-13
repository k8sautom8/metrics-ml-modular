"""
Identity Cache - Centralized State Management

All identity-related caches and mappings are managed here.
This provides a single source of truth and controlled access to global state.

Replaces scattered global dictionaries:
- DNS_CACHE
- CANON_SOURCE_MAP
- SOURCE_REGISTRY
- FORWARD_DNS_CACHE
- INSTANCE_ALIAS_MAP
"""

from typing import Dict, Optional
import json
import os


class IdentityCache:
    """
    Centralized cache for identity mappings and DNS lookups.
    
    All identity-related global state is managed here.
    Provides controlled access instead of direct dictionary modification.
    """
    
    def __init__(self):
        """Initialize all caches."""
        self.dns_cache: Dict[str, str] = {}
        self.canon_source_map: Dict[str, str] = {}
        self.source_registry: Dict[str, str] = {}
        self.forward_dns_cache: Dict[str, str] = {}
        self.instance_alias_map: Dict[str, str] = {}
        
        # Load INSTANCE_ALIAS_MAP from environment if available
        self._load_instance_alias_map_from_env()
    
    def _load_instance_alias_map_from_env(self):
        """Load INSTANCE_ALIAS_MAP from environment variable."""
        try:
            env_map = os.getenv("INSTANCE_ALIAS_MAP", "{}")
            if env_map:
                self.instance_alias_map = json.loads(env_map)
        except json.JSONDecodeError:
            # Invalid JSON - ignore
            pass
    
    # DNS Cache methods
    def get_dns(self, key: str) -> Optional[str]:
        """Get DNS cache entry."""
        return self.dns_cache.get(key)
    
    def set_dns(self, key: str, value: str):
        """Set DNS cache entry."""
        self.dns_cache[key] = value
    
    def has_dns(self, key: str) -> bool:
        """Check if DNS cache has key."""
        return key in self.dns_cache
    
    # Canon Source Map methods
    def get_canon_source(self, alias: str) -> Optional[str]:
        """Get canonical source mapping."""
        return self.canon_source_map.get(alias)
    
    def set_canon_source(self, alias: str, candidate: str):
        """Set canonical source mapping (only if candidate is valid IP)."""
        if alias and candidate:
            try:
                import ipaddress
                ipaddress.ip_address(candidate)
                self.canon_source_map.setdefault(alias, candidate)
            except (ValueError, ImportError):
                pass
    
    # Source Registry methods
    def get_source_registry(self, alias: str) -> Optional[str]:
        """Get source registry entry."""
        return self.source_registry.get(alias)
    
    def set_source_registry(self, alias: str, candidate: str):
        """Set source registry entry (only if candidate is valid IP)."""
        if alias and candidate:
            try:
                import ipaddress
                ipaddress.ip_address(candidate)
                self.source_registry.setdefault(alias, candidate)
            except (ValueError, ImportError):
                pass
    
    # Forward DNS Cache methods
    def get_forward_dns(self, name: str) -> Optional[str]:
        """Get forward DNS cache entry."""
        return self.forward_dns_cache.get(name)
    
    def set_forward_dns(self, name: str, resolved: str):
        """Set forward DNS cache entry."""
        self.forward_dns_cache[name] = resolved
    
    def has_forward_dns(self, name: str) -> bool:
        """Check if forward DNS cache has key."""
        return name in self.forward_dns_cache
    
    # Instance Alias Map methods
    def get_instance_alias(self, key: str) -> Optional[str]:
        """Get instance alias mapping."""
        return self.instance_alias_map.get(key)
    
    def set_instance_alias(self, key: str, value: str):
        """Set instance alias mapping."""
        self.instance_alias_map[key] = value
    
    def has_instance_alias(self, key: str) -> bool:
        """Check if instance alias map has key."""
        return key in self.instance_alias_map
    
    def update_instance_alias(self, updates: Dict[str, str]):
        """Update multiple instance alias mappings."""
        self.instance_alias_map.update(updates)
    
    def get_instance_alias_map(self) -> Dict[str, str]:
        """Get copy of entire instance alias map."""
        return self.instance_alias_map.copy()
    
    def clear(self):
        """Clear all caches (useful for testing)."""
        self.dns_cache.clear()
        self.canon_source_map.clear()
        self.source_registry.clear()
        self.forward_dns_cache.clear()
        # Don't clear instance_alias_map as it may be loaded from env


# Global singleton instance - defined ONCE, used everywhere
_identity_cache = IdentityCache()


def get_identity_cache() -> IdentityCache:
    """
    Get the global identity cache instance.
    
    This is the ONLY way to access identity caches.
    All functions should use this instead of accessing global dictionaries directly.
    """
    return _identity_cache


def reset_identity_cache():
    """
    Reset the identity cache (useful for testing).
    Note: This will NOT reset INSTANCE_ALIAS_MAP as it may be loaded from env.
    """
    _identity_cache.clear()
    _identity_cache._load_instance_alias_map_from_env()


