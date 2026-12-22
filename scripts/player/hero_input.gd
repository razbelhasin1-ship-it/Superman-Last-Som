class_name HeroInput
extends RefCounted
## One tick of player intent. Filled by the touch HUD (or desktop keys), read by the hero.

var move := Vector2.ZERO          ## left thumb. x right, y up/forward, already curved and dead-zoned
var rise := 0.0                   ## vertical rocker, -1..1
var boost := false                ## held or latched
var brake := false                ## pressed this tick
var flight_down := false          ## flight button is currently down
var flight_pressed := false       ## went down this tick
var flight_released := false      ## came up this tick
var land := false                 ## pressed this tick
var leap := false                 ## pressed this tick
var view := Basis.IDENTITY        ## camera orientation (-Z forward)
var pitch_sign := 1.0             ## -1 when the player inverts pitch


func clear_edges() -> void:
	brake = false
	flight_pressed = false
	flight_released = false
	land = false
	leap = false


func reset() -> void:
	move = Vector2.ZERO
	rise = 0.0
	boost = false
	flight_down = false
	clear_edges()
