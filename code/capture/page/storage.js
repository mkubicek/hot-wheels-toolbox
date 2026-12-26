// The full-size photos wait in the storage of the phone (IndexedDB) until they are sent, even if the page is closed.
//
// "full"  key -> { blob, item, source, view, near }   the photo and what is known about it
// "names" key -> { item, id }                         the number it got from the computer, once its light copy is there

const database = new Promise((resolve) => {
  try {
    const request = indexedDB.open("photo-capture", 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("full");
      request.result.createObjectStore("names");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = request.onblocked = () => resolve(null);
  } catch {
    resolve(null); // for example in a private window
  }
});

async function access(stores, mode, action) {
  const open = await database;
  if (!open) throw Error("no storage");
  return new Promise((resolve, reject) => {
    const transaction = open.transaction(stores, mode);
    const request = action(...stores.map((name) => transaction.objectStore(name)));
    transaction.oncomplete = () => resolve(request && request.result);
    transaction.onerror = transaction.onabort = () => reject(transaction.error);
  });
}

export const savePhoto = (key, photo) => access(["full"], "readwrite", (full) => full.put(photo, key));
export const getPhoto = (key) => access(["full"], "readonly", (full) => full.get(key));
export const photoKeys = () => access(["full"], "readonly", (full) => full.getAllKeys());

export const saveName = (key, name) => access(["names"], "readwrite", (names) => names.put(name, key));
export const getName = (key) => access(["names"], "readonly", (names) => names.get(key));
export const nameKeys = () => access(["names"], "readonly", (names) => names.getAllKeys());

export const forget = (key) =>
  access(["full", "names"], "readwrite", (full, names) => {
    full.delete(key);
    names.delete(key);
  }).catch(() => {});
