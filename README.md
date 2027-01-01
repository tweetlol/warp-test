# warp-test


```python
wind = wp.vec3(A*np.cos(step * omega), A*np.sin(step * omega), 0.0)
```
### rotating wind
<p align="center">
  <img src="res/rotating-wind.gif" alt="rotating wind"/>
  <img src="res/kuličky-ve-větru.gif" alt="kuličky ve větru"/>
</p>

### oscillating wind
```python
wind = wp.vec3(0.8*A + A*np.sin(step * omega + 3/2*np.pi), 0.0, 0.0)
```
<p align="center">
  <img src="res/oscillating-wind.gif" alt="oscillating wind"/>
</p>
