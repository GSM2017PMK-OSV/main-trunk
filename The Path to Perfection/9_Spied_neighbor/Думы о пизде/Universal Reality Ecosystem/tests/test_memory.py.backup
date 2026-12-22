from ure.memory import MemoryStore
from ure.models import MemoryItem

def test_add_and_retrieve():
    store = MemoryStore()
    item = MemoryItem(content="memory turns experience into language",
                       source="test", confidence=0.9)
    store.add(item)
    results = store.retrieve("memory language")
    assert results
    assert results[0][0].item_id == item.item_id

def test_private_memory_hidden_by_default():
    store = MemoryStore()
    item = MemoryItem(content="private note", source="user", access="private")
    store.add(item)
    assert store.all() == []
    assert len(store.all(include_private=True)) == 1
