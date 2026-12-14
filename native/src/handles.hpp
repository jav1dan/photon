#pragma once
#include "api.hpp"
#include <memory>
#include <unordered_map>

namespace photon {
// Never recycle a token across resource kinds or contexts on the CLI thread.
inline photon_id next_id() {
  static thread_local photon_id next = 1;
  if (!next)
    throw Error(PHOTON_INTERNAL_ERROR, "Resource handles exhausted");
  return next++;
}

template <typename T> class Handles final {
  std::unordered_map<photon_id, std::unique_ptr<T>> objects;

public:
  photon_id store(std::unique_ptr<T> object) {
    auto id = next_id();
    objects.emplace(id, std::move(object));
    return id;
  }

  T &get(photon_id id) {
    auto it = objects.find(id);
    if (it == objects.end())
      throw Error(PHOTON_INVALID_HANDLE, "Invalid resource handle or owner");
    return *it->second;
  }

  std::unique_ptr<T> take(photon_id id) {
    auto item = objects.extract(id);
    if (item.empty())
      throw Error(PHOTON_INVALID_HANDLE, "Invalid resource handle or owner");
    return std::move(item.mapped());
  }

  void erase(photon_id id) { take(id); }

  void disown() {
    for (auto &item : objects)
      item.second->disown();
    clear();
  }

  void clear() { objects.clear(); }
};
} // namespace photon
