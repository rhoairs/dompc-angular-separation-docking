"""CARLA 0.9.16 scene creation and recorder-compatible rigid panels."""

import math
from queue import Empty, Full, Queue
import time

import numpy as np

from common import DT, HERE, SUBSTEP, read_json, sha256, verify_frozen, SOURCE_MAP

CUBE_MESH = "/Engine/BasicShapes/Cube.Cube"


def connect(args):
    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.rpc_timeout)
    if args.strict_version:
        for version in (client.get_client_version(), client.get_server_version()):
            if not version.startswith("0.9.16"):
                raise RuntimeError(f"Expected CARLA 0.9.16, received {version}")
    return carla, client


def connection_args(parser):
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--rpc-timeout", type=float, default=35.)
    parser.set_defaults(strict_version=True)


def load_flat(carla, client, render):
    odr = (HERE / "flat_stage.xodr").read_text(encoding="utf-8")
    params = carla.OpendriveGenerationParameters(vertex_distance=2., max_road_length=50.,
                                                 wall_height=0., additional_width=0.,
                                                 smooth_junctions=False, enable_mesh_visibility=True)
    if hasattr(params, "enable_pedestrian_navigation"):
        params.enable_pedestrian_navigation = False
    world = client.generate_opendrive_world(odr, params)
    set_sync(world, render)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    return world


def set_sync(world, render):
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.substepping = True
    settings.max_substep_delta_time = SUBSTEP
    settings.max_substeps = 2
    settings.no_rendering_mode = not render
    world.apply_settings(settings)


def manifest_for(case, layout=None):
    manifest = read_json(HERE / f"scene_manifest_{case}.json")
    if manifest["frozen_sha256"] != verify_frozen() or manifest["map_sha256"] != sha256(SOURCE_MAP):
        raise RuntimeError("Manifest input fingerprint mismatch")
    if layout is not None and layout != manifest["layout"]:
        changes = manifest["native_layout_edits"]
        if layout != "native_union" or changes is None:
            raise ValueError(f"Layout {layout} is unavailable for {case}")
        removed = set(changes["drop_wall_ids"])
        manifest["walls"] = ([wall for wall in manifest["walls"] if wall["id"] not in removed]
                             + changes["restore_walls"])
        manifest["layout"] = layout
        check = manifest["precheck"]
        check["final_walls"] = check["native_union_walls"]
        check["physical_candidate"] = all(
            (check[key]["continuous_positive_clearance_lb_m"] or 0.) > 0
            for key in ("final_walls", "obstacles"))
    return manifest


def transform(carla, xyz, angles=(0., 0., 0.)):
    pitch, yaw, roll = angles
    return carla.Transform(carla.Location(*map(float, xyz)),
                           carla.Rotation(pitch=float(pitch), yaw=float(yaw), roll=float(roll)))


def xyz(vector):
    return np.array([vector.x, vector.y, vector.z], dtype=float)


def angles(rotation):
    return np.array([rotation.pitch, rotation.yaw, rotation.roll], dtype=float)


def line_centers(length, unit):
    count = int(math.ceil(length / unit - 1e-10))
    if count == 1:
        return [0.]
    return np.linspace(-(length - unit) / 2, (length - unit) / 2, count)


def cube_tiles(specs):
    for spec in specs:
        length, width, height = spec["size_m"]
        x, y, yaw = spec["carla"]["pose"]
        side = min(length, width, height)
        if side < .012:
            raise ValueError(f"Wall fragment too small for rigid cube tiling: {spec['id']}")
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        for tx in line_centers(length, side):
            for ty in line_centers(width, side):
                for tz in line_centers(height, side):
                    yield dict(name=spec["id"], xyz=[x + c * tx - s * ty, y + s * tx + c * ty,
                                                     height / 2 + tz], yaw=yaw, side_m=side)


def tile_key(location, yaw, side):
    return (*np.round(location, 4), round(float((yaw + 180) % 360 - 180), 2), round(float(side), 5))


def spawn_tiles(carla, client, world, tiles, *, mesh_path=CUBE_MESH, missing_only=False):
    expected = {tile_key(tile["xyz"], tile["yaw"], tile["side_m"]): tile for tile in tiles}
    existing = {}
    if missing_only:
        for actor in world.get_actors().filter("static.prop.mesh"):
            tf = actor.get_transform()
            attributes = actor.attributes
            if attributes.get("mesh_path") != mesh_path:
                continue
            key = tile_key(xyz(tf.location), tf.rotation.yaw, attributes.get("scale", -1))
            if key in expected:
                if key in existing:
                    raise RuntimeError(f"Duplicate replayed static cube at {key}")
                existing[key] = actor.id
    create = []
    for key, tile in expected.items():
        if key in existing:
            continue
        bp = world.get_blueprint_library().find("static.prop.mesh")
        bp.set_attribute("mesh_path", mesh_path)
        bp.set_attribute("scale", str(tile["side_m"]))
        bp.set_attribute("mass", "0")
        tf = transform(carla, tile["xyz"], (0., tile["yaw"], 0.))
        create.append((tile, carla.command.SpawnActor(bp, tf)))
    actor_ids = {}
    for offset in range(0, len(create), 256):
        part = create[offset:offset + 256]
        responses = client.apply_batch_sync([cmd for _, cmd in part], False)
        for (tile, _), reply in zip(part, responses, strict=True):
            if reply.error:
                raise RuntimeError(f"Failed to spawn {tile['name']}: {reply.error}")
            actor_ids[reply.actor_id] = tile["name"]
    return actor_ids, dict(expected=len(expected), replayed=len(existing), spawned=len(actor_ids))


def probe_cube(carla, world, center, side, atol=.006):
    """Ray-cast all six faces against one isolated rigid 1 m mesh instance."""
    center = np.asarray(center)
    result = []
    for direction in np.concatenate((np.eye(3), -np.eye(3))):
        origin = center + direction * (side / 2 + .15)
        hits = world.cast_ray(carla.Location(*origin), carla.Location(*center))
        measured = min((np.linalg.norm(xyz(hit.location) - origin) for hit in hits), default=np.inf)
        result.append(float(measured))
    if not np.allclose(result, .15, atol=atol):
        raise RuntimeError(f"Rigid cube ray validation failed, face distances={result}")
    return result


def verify_scene_faces(carla, world, specs):
    """Check the exterior obstacle faces against the calibrated panel asset."""
    report = {}
    for spec in specs:
        points = np.array(spec["carla"]["vertices"])
        xy = np.mean(points, axis=0)
        lengths = []
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            mid = (a + b) / 2
            normal = mid - xy
            normal /= np.linalg.norm(normal)
            first = np.r_[mid + .08 * normal, .30]
            last = np.r_[mid - .025 * normal, .30]
            hits = world.cast_ray(carla.Location(*first), carla.Location(*last))
            lengths.append(min((float(np.linalg.norm(xyz(hit.location) - first)) for hit in hits),
                               default=None))
        if any(d is None or abs(d - .08) > .008 for d in lengths):
            raise RuntimeError(f"Obstacle physical face audit failed for {spec['id']}: {lengths}")
        report[spec["id"]] = lengths
    return report


def rgb_camera(carla, world, pose, mount=None):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    for name, value in dict(image_size_x=1920, image_size_y=1080, fov=90, sensor_tick=0.).items():
        bp.set_attribute(name, str(value))
    sensor = world.spawn_actor(bp, pose, attach_to=mount, attachment_type=carla.AttachmentType.Rigid)
    images = Queue(maxsize=64)
    overflow = []
    def receive(image):
        try:
            images.put_nowait(image)
        except Full:
            overflow.append(image.frame)
    sensor.listen(receive)
    return sensor, images, overflow


def first_test_images(world, images, output, *, seconds=25):
    deadline = time.monotonic() + seconds
    frames = []
    while len(frames) < 3 and time.monotonic() < deadline:
        world.tick()
        try:
            image = images.get(timeout=.25)
        except Empty:
            continue
        samples = np.frombuffer(image.raw_data, np.uint8).reshape(1080, 1920, 4)[::12, ::12, :3]
        if int(samples.max()) < 12 or samples.std() < 2:
            continue
        image.save_to_disk(str(output / f"rgb_{image.frame}.png"))
        frames.append(image.frame)
    if len(set(frames)) < 3:
        raise RuntimeError("Timed out before receiving three distinct, illuminated RGB frames")
    return frames


def recorder_start(client, path):
    message = client.start_recorder(str(path.resolve()), True)
    if "error" in message.lower() or "failed" in message.lower():
        raise RuntimeError(message)
    return message


def recorder_replay(client, path):
    client.set_replayer_time_factor(1.)
    message = client.replay_file(str(path.resolve()), 0., 0., 0, False)
    if "not found" in message.lower() or "error" in message.lower() or "failed" in message.lower():
        raise RuntimeError(message)
    return message
